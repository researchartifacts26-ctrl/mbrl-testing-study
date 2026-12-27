#!/usr/bin/env python3
"""Bounded known-path Crafter artifact inventory. Standard library only.

Colab: %run /content/Crafter_Readonly_Native_Asset_Audit_v1.py
CLI: python Crafter_Readonly_Native_Asset_Audit_v1.py --output-dir /content/NEW_DIR

This never loads an RL model, imports an environment, runs pickle, reads weight
contents, trains, resets, launches a campaign, or modifies source artifacts.
NPZ envelopes are bounded; only inner NPY headers are interpreted, never arrays.
An audit completion is NOT a native-readiness or method-validity confirmation.
"""

from __future__ import annotations

import argparse
import ast
import collections
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import pickletools
import re
import stat
import struct
import sys
import uuid
import zipfile


MIB = 1024 * 1024
DEFAULT_ARCHIVE = "/content/drive/MyDrive/mbrl-testing-frameworks-empirical-study/agents/dreamerv3/crafter/crafter_full_complete.zip"
DEFAULT_ROOTS = (
    "/content/drive/MyDrive/mbrl-testing-revision/dreamerv3_crafter/dreamerv3_crafter_revision_v1",
    "/content/mbrl_testing_revision/dreamerv3_crafter/dreamerv3_crafter_revision_v1",
)
HARD_CAPS = {
    "source_read_bytes": 64 * MIB,
    "metadata_member_bytes": 2 * MIB,
    "replay_npz_member_bytes": 20 * MIB,
    "replay_npz_samples": 3,
    "outer_directory_bytes": 16 * MIB,
    "outer_member_count": 10000,
    "nested_directory_bytes": 256 * 1024,
    "nested_member_count": 128,
    "npy_header_bytes": 8192,
    "native_directories_per_root": 32,
    "reference_directories_per_root": 8,
    "pickle_metadata_bytes": 65536,
    "jsonl_fields": 256,
}
KNOWN_SMALL = {
    "crafter_full/config.yaml": {"size_bytes": 4385, "crc32": 2096679858},
    "crafter_full/metrics.jsonl": {"size_bytes": 1101642, "crc32": 3873052779},
    "crafter_full/scores.jsonl": {"size_bytes": 517684, "crc32": 3931140534},
}
HELD_RUNS = {
    "F-Oracle": "3f37c4a93a2556b5232b55bc11e2a9535c47f4d72c53905f8c592c4cf05fcc43",
    "CUSUM-RL": "c0a0b3695fa8f6f0fa91819bee6a7dddf59b947661114bea38c4fd5bc88d1be0",
}


class AuditLimit(Exception):
    pass


class Budget:
    def __init__(self, limit):
        self.limit = int(limit)
        self.used = 0

    def reserve_check(self, count):
        if count < 0 or count > self.limit - self.used:
            raise AuditLimit("total_source_read_cap")

    def add(self, count):
        self.reserve_check(count)
        self.used += count


class BudgetFile:
    """Count physical source reads, including ZIP central-directory reads."""

    def __init__(self, handle, budget):
        self.handle, self.budget = handle, budget
        self.name = str(getattr(handle, "name", ""))
        pos = handle.tell()
        handle.seek(0, 2)
        self.size = handle.tell()
        handle.seek(pos)

    def read(self, count=-1):
        count = max(0, self.size - self.tell()) if count < 0 else count
        count = min(count, max(0, self.size - self.tell()))
        self.budget.reserve_check(count)
        data = self.handle.read(count)
        self.budget.add(len(data))
        return data

    def seek(self, offset, whence=0):
        return self.handle.seek(offset, whence)

    def tell(self):
        return self.handle.tell()

    def seekable(self):
        return True


def safe_name(name):
    path = PurePosixPath(name)
    return bool(name) and "\x00" not in name and "\\" not in name and not path.is_absolute() and ".." not in path.parts


def zip_directory_guard(handle, *, bytes_cap, member_cap):
    """Bound ZIP metadata BEFORE ZipFile allocates its central directory."""
    handle.seek(0, 2)
    size = handle.tell()
    if size < 22:
        raise ValueError("not_a_zip_or_truncated_end_record")
    # Do not scan the last 64 KiB: in a small ZIP that could read a weight
    # payload. The known original format has an uncommented end record.
    handle.seek(size - 22)
    start = handle.tell()
    tail = handle.read(22)
    pos = 0
    if len(tail) != 22 or tail[:4] != b"PK\x05\x06":
        raise ValueError("uncommented_zip_end_record_required; payload_scanning_disabled")
    end = struct.unpack_from("<4s4H2LH", tail, pos)
    _, disk, central_disk, disk_count, total_count, central_size, central_offset, comment_size = end
    if pos + 22 + comment_size != len(tail):
        raise ValueError("zip_trailing_or_ambiguous_end_record")
    if disk or central_disk:
        raise ValueError("multidisk_zip_not_supported")
    if total_count == 65535 or central_size == 0xFFFFFFFF or central_offset == 0xFFFFFFFF:
        end_position = start + pos
        if end_position < 20:
            raise ValueError("zip64_locator_missing")
        handle.seek(end_position - 20)
        locator = handle.read(20)
        if len(locator) != 20:
            raise ValueError("zip64_locator_truncated")
        sig, locator_disk, zip64_offset, disk_total = struct.unpack("<4sLQL", locator)
        if sig != b"PK\x06\x07" or locator_disk or disk_total != 1:
            raise ValueError("zip64_locator_invalid")
        handle.seek(zip64_offset)
        raw = handle.read(56)
        if len(raw) != 56:
            raise ValueError("zip64_end_truncated")
        fields = struct.unpack("<4sQ2H2L4Q", raw)
        if fields[0] != b"PK\x06\x06" or not 44 <= fields[1] <= 1024 or fields[4] or fields[5]:
            raise ValueError("zip64_end_invalid")
        disk_count, total_count, central_size, central_offset = fields[6:10]
    if disk_count != total_count:
        raise ValueError("multidisk_count_mismatch")
    if total_count > member_cap or central_size > bytes_cap:
        raise AuditLimit("zip_central_directory_cap")
    if central_offset < 0 or central_offset + central_size > size:
        raise ValueError("zip_central_directory_bounds")
    handle.seek(0)
    return {"member_count_recorded": total_count, "central_directory_bytes": central_size}


def header_schema(data, caps):
    """Read nested ZIP directory and NPY headers; never deserialize NPY arrays."""
    stream = io.BytesIO(data)
    directory = zip_directory_guard(stream, bytes_cap=caps["nested_directory_bytes"], member_cap=caps["nested_member_count"])
    out = {"directory": directory, "arrays": [], "array_payloads_loaded": False}
    with zipfile.ZipFile(stream) as npz:
        infos = npz.infolist()
        duplicates = {n for n, count in collections.Counter(i.filename for i in infos).items() if count > 1}
        for info in infos:
            entry = {"member": info.filename, "uncompressed_bytes": info.file_size}
            out["arrays"].append(entry)
            if not safe_name(info.filename) or info.filename in duplicates or stat.S_ISLNK(info.external_attr >> 16):
                entry["status"] = "unsafe_or_duplicate_member_skipped"
                continue
            if not info.filename.endswith(".npy") or info.flag_bits & 1:
                entry["status"] = "not_an_unencrypted_npy_header"
                continue
            try:
                with npz.open(info) as source:
                    magic = source.read(8)
                    if len(magic) != 8 or magic[:6] != b"\x93NUMPY" or magic[6] not in (1, 2, 3):
                        raise ValueError("unsupported_npy_header")
                    size_bytes = 2 if magic[6] == 1 else 4
                    raw_len = source.read(size_bytes)
                    if len(raw_len) != size_bytes:
                        raise ValueError("truncated_npy_length")
                    header_len = int.from_bytes(raw_len, "little")
                    if header_len > caps["npy_header_bytes"]:
                        raise AuditLimit("npy_header_cap")
                    raw_header = source.read(header_len)
                    if len(raw_header) != header_len:
                        raise ValueError("truncated_npy_header")
                    value = ast.literal_eval(raw_header.decode("utf-8" if magic[6] == 3 else "latin1"))
                    if not isinstance(value, dict) or not {"descr", "shape", "fortran_order"} <= value.keys():
                        raise ValueError("invalid_npy_header_schema")
                    shape = value["shape"]
                    if not isinstance(shape, tuple) or len(shape) > 32 or any(not isinstance(x, int) or x < 0 for x in shape):
                        raise ValueError("invalid_npy_shape")
                    entry.update(status="header_read", shape=list(shape), dtype=repr(value["descr"])[:1000],
                                 fortran_order=bool(value["fortran_order"]), header_bytes=header_len,
                                 object_dtype_possible="O" in repr(value["descr"]))
            except Exception as error:
                entry.update(status="header_unavailable", error_type=type(error).__name__, reason=str(error)[:200])
    keys = [x["member"].removesuffix(".npy") for x in out["arrays"]]
    out["possible_provenance_keys"] = [x for x in keys if re.search(r"seed|world|config|uuid|time|step|first|last|terminal|done|id", x, re.I)]
    out["chronology_verified"] = False
    out["configuration_replayability_verified"] = False
    out["interpretation"] = "Names and shapes only; array values, stream continuity, terminal semantics and seed provenance were not verified."
    return out


def scalar_pickle_schema(data):
    """Disassemble tiny metadata only. No pickle.load/loads or reduction execution."""
    ops = list(pickletools.genops(data))
    if len(ops) > 1024:
        raise AuditLimit("pickle_opcode_cap")
    names = [op.name for op, _, _ in ops]
    simple = {"PROTO", "FRAME", "STOP", "MEMOIZE", "NONE", "NEWTRUE", "NEWFALSE", "INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4"}
    out = {"opcode_names": names[:80], "opcode_count": len(names), "pickle_executed": False,
           "only_simple_scalar_opcodes": set(names) <= simple}
    values = [arg for op, arg, _ in ops if op.name in {"INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4"}]
    if out["only_simple_scalar_opcodes"] and len(values) == 1 and isinstance(values[0], int) and abs(values[0]) < 2**63:
        out["simple_integer_candidate"] = values[0]
    elif out["only_simple_scalar_opcodes"] and "NONE" in names and not values:
        out["simple_none_candidate"] = True
    return out


def numeric_leaves(value, prefix="", depth=0):
    if depth > 4 or not isinstance(value, dict):
        return
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, dict):
            yield from numeric_leaves(item, name, depth + 1)
        elif isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item):
            yield name, item


def summarize_jsonl(data, caps):
    count, malformed, stats_by_key, keys = 0, 0, {}, set()
    for line in data.decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, TypeError):
            malformed += 1
            continue
        count += 1
        if isinstance(row, dict):
            keys.update(str(k) for k in row)
        for key, value in numeric_leaves(row):
            if key not in stats_by_key:
                if len(stats_by_key) >= caps["jsonl_fields"]:
                    continue
                stats_by_key[key] = {"count": 0, "first": value, "last": value, "min": value, "max": value}
            field = stats_by_key[key]
            field.update(count=field["count"] + 1, last=value, min=min(field["min"], value), max=max(field["max"], value))
    return {"json_rows": count, "malformed_lines": malformed, "top_level_keys": sorted(keys)[:256],
            "numeric_fields": stats_by_key, "values_are_recorded_log_fields_not_recertified_training_counts": True}


def summarize_yaml(data):
    allowed = {"task", "seed", "batch_size", "batch_length", "run.steps", "run.train_ratio", "run.envs", "env.amount", "env.crafter.length", "env.crafter.size", "env.crafter.reward", "agent.horizon", "replay.size", "replay.fracs.uniform", "jax.platform", "jax.policy_devices", "jax.train_devices"}
    stack, selected = [], {}
    for line in data.decode("utf-8", errors="replace").splitlines():
        match = re.match(r"^( *)([A-Za-z_][A-Za-z0-9_.-]*):(?:\s+(.*))?$", line)
        if not match:
            continue
        indentation, key, value = len(match[1]), match[2], match[3]
        while stack and stack[-1][0] >= indentation:
            stack.pop()
        full = ".".join([entry[1] for entry in stack] + [key])
        if value is None or not value.strip():
            stack.append((indentation, key))
        elif full in allowed:
            selected[full] = value[:300]
    return {"selected_scalar_text": selected, "parser": "restricted_indentation_metadata_reader; not a full YAML interpretation"}


def summarize_json(data):
    value = json.loads(data)
    if not isinstance(value, dict):
        return {"root_type": type(value).__name__, "length": len(value) if isinstance(value, list) else None}
    out = {"top_level_keys": sorted(value)[:150]}
    selected = ("status", "reason", "origin_kind", "training_instance_id", "independent_block", "optimizer_updates", "physical_steps", "steps", "max_updates", "chronology_verified", "training_identity", "dataset_split_id", "role", "model_id", "artifact_id", "inference_only", "source_commit", "source_provenance", "origin", "exposure_window")
    out["selected_fields"] = {k: v for k in selected if isinstance((v := value.get(k)), (str, int, float, bool)) or (k in value and v is None)}
    for key in ("rows", "epochs", "assets", "training_cases", "training_configurations", "members"):
        if isinstance(value.get(key), list):
            out[f"{key}_count"] = len(value[key])
            if value[key] and isinstance(value[key][0], dict):
                out[f"{key}_first_record_keys"] = sorted(value[key][0])[:80]
    for key in ("native_learning", "reference"):
        obj = value.get(key)
        if isinstance(obj, dict):
            out[key] = {k: v for k, v in obj.items() if isinstance(v, (str, int, float, bool)) or v is None}
    if isinstance(value.get("checkpoint_counters"), dict):
        out["checkpoint_counters"] = value["checkpoint_counters"]
    out["referenced_paths_followed"] = False
    return out


def content_summary(name, data, caps):
    if name.endswith(".jsonl"):
        return summarize_jsonl(data, caps)
    if name.endswith(".json"):
        return summarize_json(data)
    if name.endswith((".yaml", ".yml")):
        return summarize_yaml(data)
    if name.endswith(".pkl"):
        return scalar_pickle_schema(data)
    if PurePosixPath(name).name == "latest":
        text = data.decode("utf-8", errors="replace").strip()
        return {"checkpoint_label": text if re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", text) else None}
    return {"byte_count": len(data)}


def member_record(info):
    return {"name": info.filename, "size_bytes": info.file_size, "compressed_bytes": info.compress_size,
            "crc32": info.CRC, "compression": info.compress_type}


def read_zip_member(zf, info, *, cap, duplicate_names):
    if not safe_name(info.filename) or info.filename in duplicate_names or stat.S_ISLNK(info.external_attr >> 16):
        raise ValueError("unsafe_or_duplicate_zip_member")
    if info.flag_bits & 1:
        raise ValueError("encrypted_zip_member_skipped")
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError("unsupported_compression_skipped")
    if info.file_size > cap or info.compress_size > cap:
        raise AuditLimit("member_read_cap")
    with zf.open(info) as source:
        data = source.read(info.file_size)
    if len(data) > cap or len(data) != info.file_size:
        raise AuditLimit("member_size_or_read_cap_mismatch")
    return data


def audit_archive(path, budget, caps, *, replay_samples):
    out = {"path": str(path), "status": "unavailable", "full_archive_hashed": False, "weights_read_or_hashed": False,
           "small_members": [], "replay_header_samples": []}
    inventory = []
    if not path.is_file():
        out["reason"] = "known_archive_not_available_at_this_path"
        return out, inventory
    info = path.stat()
    out.update(archive_size_bytes=info.st_size, archive_mtime_ns=info.st_mtime_ns)
    try:
        with path.open("rb") as raw:
            counted = BudgetFile(raw, budget)
            out["directory"] = zip_directory_guard(counted, bytes_cap=caps["outer_directory_bytes"], member_cap=caps["outer_member_count"])
            with zipfile.ZipFile(counted) as archive:
                infos = archive.infolist()
                duplicates = {name for name, n in collections.Counter(i.filename for i in infos).items() if n > 1}
                out["duplicate_names"] = sorted(duplicates)[:100]
                inventory = [member_record(i) for i in infos]
                out["member_count"] = len(infos)
                out["unsafe_member_names"] = [i.filename for i in infos if not safe_name(i.filename)][:50]
                by_name = {i.filename: i for i in infos}
                out["captured_small_member_inventory_comparison"] = {
                    name: name in by_name and by_name[name].file_size == expected["size_bytes"] and by_name[name].CRC == expected["crc32"]
                    for name, expected in KNOWN_SMALL.items()
                }
                candidates = [i for i in infos if i.filename in KNOWN_SMALL or i.filename == "crafter_full/ckpt/latest" or
                              (re.fullmatch(r"crafter_full/ckpt/[^/]+/(step\.pkl|replay\.pkl|done)", i.filename) is not None)]
                out["checkpoint_weight_candidates_metadata_only"] = [member_record(i) for i in infos if re.fullmatch(r"crafter_full/ckpt/[^/]+/agent(?:-[^/]+)?\.pkl", i.filename)]
                for item in candidates[:16]:
                    row = member_record(item)
                    out["small_members"].append(row)
                    try:
                        cap = min(caps["metadata_member_bytes"], caps["pickle_metadata_bytes"]) if item.filename.endswith(".pkl") else caps["metadata_member_bytes"]
                        data = read_zip_member(archive, item, cap=cap, duplicate_names=duplicates)
                        row.update(status="read", sha256=hashlib.sha256(data).hexdigest(), summary=content_summary(item.filename, data, caps))
                    except Exception as error:
                        row.update(status="skipped_or_unavailable", error_type=type(error).__name__, reason=str(error)[:200])
                replay = sorted([i for i in infos if re.fullmatch(r"crafter_full/replay/[^/]+\.npz", i.filename)], key=lambda i: i.filename)
                out["replay_chunk_inventory_count"] = len(replay)
                out["replay_chunk_inventory_uncompressed_bytes"] = sum(i.file_size for i in replay)
                eligible = [i for i in replay if i.file_size <= caps["replay_npz_member_bytes"] and i.compress_size <= caps["replay_npz_member_bytes"]]
                out["replay_chunks_within_member_cap"] = len(eligible)
                if replay_samples and eligible:
                    indices = sorted({round(k * (len(eligible) - 1) / max(1, replay_samples - 1)) for k in range(replay_samples)})
                    for index in indices:
                        item = eligible[index]
                        row = member_record(item)
                        out["replay_header_samples"].append(row)
                        try:
                            data = read_zip_member(archive, item, cap=caps["replay_npz_member_bytes"], duplicate_names=duplicates)
                            row.update(status="headers_inspected", schema=header_schema(data, caps),
                                       npz_content_sha256=None, reason_no_content_hash="Only small metadata inputs are hashed; replay identity is not authenticated by this audit.")
                        except Exception as error:
                            row.update(status="skipped_or_unavailable", error_type=type(error).__name__, reason=str(error)[:200])
                out["status"] = "inventory_completed"
    except Exception as error:
        out.update(status="archive_audit_incomplete", error_type=type(error).__name__, reason=str(error)[:200])
    return out, inventory


def within(path, parent):
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def inspect_known_file(root, relative, budget, caps, *, read=True):
    path = root / relative
    row = {"relative_path": str(relative), "status": "unavailable"}
    if not within(path.resolve(), root.resolve()):
        return {**row, "reason": "symlink_or_path_escapes_source_root"}
    if path.is_symlink():
        return {**row, "reason": "symlink_skipped"}
    if not path.is_file():
        return {**row, "reason": "known_file_absent"}
    info = path.stat()
    row.update(size_bytes=info.st_size, mtime_ns=info.st_mtime_ns)
    if not read:
        return {**row, "status": "metadata_only", "content_read": False}
    try:
        if info.st_size > caps["metadata_member_bytes"]:
            raise AuditLimit("metadata_member_cap")
        with path.open("rb") as source:
            counted = BudgetFile(source, budget)
            if counted.size != info.st_size or counted.size > caps["metadata_member_bytes"]:
                raise AuditLimit("metadata_size_changed_or_cap")
            data = counted.read(info.st_size)
        after = path.stat()
        if len(data) != info.st_size or after.st_size != info.st_size or after.st_mtime_ns != info.st_mtime_ns:
            raise AuditLimit("metadata_size_changed_or_cap")
        row.update(status="read", sha256=hashlib.sha256(data).hexdigest(), summary=content_summary(str(relative), data, caps))
    except Exception as error:
        row.update(status="skipped_or_unavailable", error_type=type(error).__name__, reason=str(error)[:200])
    return row


def bounded_child_names(root, relative, cap):
    path = root / relative
    if not within(path.resolve(), root.resolve()) or not path.is_dir() or path.is_symlink():
        return [], False
    names, truncated = [], False
    with os.scandir(path) as children:
        for count, entry in enumerate(children):
            if count >= cap:
                truncated = True
                break
            if entry.is_dir(follow_symlinks=False) and re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", entry.name):
                names.append(entry.name)
    return sorted(names), truncated


def audit_study_root(root, budget, caps):
    out = {"path": str(root), "exists": root.is_dir(), "files": [], "native_artifact_directories": [], "held_tail_metadata": []}
    if not root.is_dir():
        return out
    for name in ("effective_config.json", "study_manifest.json", "staged_manifest.json", "source_inventory.json", "subject_description.json", "inference_export.json", "workload_plan.json"):
        out["files"].append(inspect_known_file(root, Path("metadata") / name, budget, caps))
    names, truncated = bounded_child_names(root, Path("artifacts/native_learning"), caps["native_directories_per_root"])
    out["native_directory_listing_truncated"] = truncated
    for name in names:
        relative = Path("artifacts/native_learning") / name
        out["native_artifact_directories"].append({"name": name, "files": [inspect_known_file(root, relative / f, budget, caps) for f in
             ("native_receipt.json", "learning_progress.json", "prospective_job.json")]})
    names, truncated = bounded_child_names(root, Path("artifacts/reference_datasets"), caps["reference_directories_per_root"])
    out["reference_directory_listing_truncated"] = truncated
    out["reference_manifests"] = [inspect_known_file(root, Path("artifacts/reference_datasets") / name / "dataset_manifest.json", budget, caps) for name in names]
    for framework, run_id in HELD_RUNS.items():
        for record in range(20, 25):
            row = inspect_known_file(root, Path("runs/rep_01") / run_id / "commits/0000" / f"{record:08d}.json.gz", budget, caps, read=False)
            row["framework"] = framework
            out["held_tail_metadata"].append(row)
    return out


def finite_json(value):
    """Keep malformed nonfinite metadata from preventing an error receipt."""
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_value": str(value)}
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    return value


def run_audit(archive, roots, output_dir, *, caps=None, replay_samples=3, ignored_notebook_arguments=0):
    caps = dict(HARD_CAPS if caps is None else caps)
    if set(caps) != set(HARD_CAPS) or any(not isinstance(v, int) or v < 0 or v > HARD_CAPS[k] for k, v in caps.items()):
        raise ValueError("Caps must be nonnegative and no larger than fixed hard limits")
    if not 0 <= replay_samples <= caps["replay_npz_samples"]:
        raise ValueError("Replay sample count exceeds fixed hard limit")
    archive = Path(archive).expanduser().resolve()
    roots = [Path(p).expanduser().resolve() for p in roots]
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError("Choose a new output directory; existing output is never overwritten")
    protected = [*roots, archive.parent]
    if any(within(output_dir, source) for source in protected):
        raise ValueError("Output directory must be outside every original source/archive directory")
    output_dir.mkdir(parents=True, exist_ok=False)
    budget = Budget(caps["source_read_bytes"])
    report = {
        "diagnostic": "crafter_readonly_native_asset_audit_v1", "status": "AUDIT_INCOMPLETE",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "scope": "bounded_explicit_known_paths_only",
        "native_readiness_confirmed": False, "framework_effectiveness_established": False,
        "new_resets_requested": 0, "new_learning_jobs": 0, "campaign_launched": False,
        "packages_installed": False, "model_or_environment_imported": False, "pickle_executed": False,
        "weights_loaded_or_hashed": False, "source_writes": False, "caps": caps,
        "ignored_notebook_kernel_arguments": ignored_notebook_arguments,
        "limits": ["An inventory or header does not establish replay continuity or native applicability.",
                   "No original or mutant learning population is created or validated.",
                   "Recorded counter fields are not independently reconstructed training exposure.",
                   "A missing file at these named paths is not a whole-machine or whole-Drive absence claim.",
                   "Held journal tails are only checked for file presence and size; journal authentication remains separate."],
        "study_roots": [], "errors": [],
    }
    inventory = []
    try:
        # Small study metadata/receipts take priority over optional replay envelopes.
        for root in roots:
            try:
                report["study_roots"].append(audit_study_root(root, budget, caps))
            except Exception as error:
                report["study_roots"].append({"path": str(root), "status": "root_audit_incomplete", "error_type": type(error).__name__, "reason": str(error)[:200]})
        report["archive"], inventory = audit_archive(archive, budget, caps, replay_samples=replay_samples)
        report["status"] = "READ_ONLY_AUDIT_FINISHED" if report["archive"]["status"] == "inventory_completed" else "READ_ONLY_AUDIT_FINISHED_WITH_GAPS"
    except Exception as error:
        report["errors"].append({"error_type": type(error).__name__, "reason": str(error)[:300]})
    report["source_bytes_read"] = budget.used
    report["source_read_cap_respected"] = budget.used <= budget.limit
    report["next_step"] = "Return this report and ZIP for review. Do not enable native learning or infer native readiness from this audit."
    report_path = output_dir / "asset_audit.json"
    inventory_path = output_dir / "archive_member_inventory.json"
    report = finite_json(report)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    inventory_path.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    readme = output_dir / "README.txt"
    readme.write_text("Read-only known-path audit. No native readiness/effectiveness confirmation.\nThe report summarizes metadata; the inventory contains ZIP member names, sizes and CRCs.\nReplay schemas contain NPY headers only, not array values. No models or weights are exported.\nNo pickle was executed; tiny metadata pickle opcodes may be disassembled.\nNo reset, training, campaign or original evidence write occurred.\n", encoding="utf-8")
    export_path = output_dir / "Crafter_Readonly_Native_Asset_Audit_Result.zip"
    with zipfile.ZipFile(export_path, "w", zipfile.ZIP_DEFLATED) as export:
        for path in (report_path, inventory_path, readme):
            export.write(path, path.name)
    print(json.dumps({"status": report["status"], "native_readiness_confirmed": False,
                      "source_bytes_read": budget.used, "source_read_cap_bytes": budget.limit,
                      "report": str(report_path), "export_zip": str(export_path),
                      "new_resets_requested": 0, "new_learning_jobs": 0, "weights_loaded_or_hashed": False}, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", default=DEFAULT_ARCHIVE, help="One explicit original ZIP path; no search is performed")
    parser.add_argument("--study-root", action="append", default=None, help="Explicit known study root; replaces default roots when supplied")
    parser.add_argument("--output-dir", default=None, help="New separate directory outside source roots; default is timestamped under /content")
    parser.add_argument("--skip-replay-headers", action="store_true", help="Inspect only ZIP inventory and small metadata")
    args, extra = parser.parse_known_args(argv)
    notebook = argv is None and ("ipykernel" in sys.modules or "google.colab" in sys.modules)
    if extra and not notebook:
        parser.error("unrecognized arguments: " + " ".join(extra))
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or f"/content/crafter_native_asset_audit_{stamp}_{uuid.uuid4().hex[:8]}"
    try:
        run_audit(args.archive, args.study_root if args.study_root is not None else DEFAULT_ROOTS, output_dir,
                  replay_samples=0 if args.skip_replay_headers else 3, ignored_notebook_arguments=len(extra))
        return 0
    except Exception as error:
        print(json.dumps({"status": "AUDIT_OUTPUT_NOT_CREATED", "error_type": type(error).__name__, "error": str(error),
                          "native_readiness_confirmed": False, "new_resets_requested": 0, "new_learning_jobs": 0,
                          "weights_loaded_or_hashed": False}, indent=2))
        return 2


if __name__ == "__main__":
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
