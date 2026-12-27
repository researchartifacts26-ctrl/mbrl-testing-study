"""I/O support for a saved-evidence, presentation-only Connect Four revision.

This module does not import experiment code, discover campaigns, repair inputs,
or run scientific audits. Every selected input is pinned by an external contract
embedded with the reporting code. All source files remain read-only.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
import uuid
import zipfile


VERSION = "connect4_saved_report_io_v3_observations"
MAX_INPUT_FILE_BYTES = 128 * 1024 * 1024
MAX_BUNDLE_ENTRIES = 20000
AMENDMENT_KEYS = ("starla", "native", "muprl", "observations")


def safe_relative(name):
    if not isinstance(name, str) or not name or "\\" in name or "\x00" in name:
        raise ValueError("Unsafe relative file path: " + repr(name))
    parts = name.split("/")
    if any(p in ("", ".", "..") for p in parts) or ":" in parts[0]:
        raise ValueError("Unsafe relative file path: " + repr(name))
    path = PurePosixPath(name)
    if path.is_absolute():
        raise ValueError("Absolute path is not a relative member: " + name)
    return path


def no_symlinks(path):
    path = Path(path).expanduser()
    if not path.is_absolute():
        raise ValueError("Use an explicit absolute path: " + str(path))
    if any(p in (".", "..") for p in path.parts):
        raise ValueError("Dot components are not allowed: " + str(path))
    for candidate in reversed([path, *path.parents]):
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode):
            raise ValueError("Symlink paths are not accepted: " + str(candidate))
    return path


def digest(path):
    path = no_symlinks(path)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _record(record, path_key):
    if not isinstance(record, dict):
        raise ValueError("Input records must be objects")
    name = record.get(path_key)
    relative = safe_relative(name)
    if path_key == "filename" and len(relative.parts) != 1:
        raise ValueError("An amendment/receipt filename must be a basename")
    size = record.get("bytes")
    checksum = record.get("sha256")
    if isinstance(size, bool) or not isinstance(size, int) or not 0 <= size <= MAX_INPUT_FILE_BYTES:
        raise ValueError("Invalid or excessive pinned input size: " + str(name))
    if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("Invalid pinned SHA256: " + str(name))
    return {**record, path_key: name}


def load_contract(contract_path):
    contract_path = no_symlinks(contract_path)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    rows = [_record(r, "path") for r in contract.get("base_publication", [])]
    if not rows or len({r["path"] for r in rows}) != len(rows):
        raise ValueError("The saved-publication contract is empty or contains duplicate paths")
    amendments = contract.get("amendments", {})
    if set(amendments) != set(AMENDMENT_KEYS):
        raise ValueError("The input contract must pin STARLA, native closure, muPRL retry and the reviewed observation export")
    amendments = {k: _record(amendments[k], "filename") for k in AMENDMENT_KEYS}
    if len({r["filename"] for r in amendments.values()}) != len(AMENDMENT_KEYS):
        raise ValueError("Amendment filenames must be unique")
    receipts = {k: _record(v, "filename") for k, v in contract.get("receipts", {}).items()}
    if len({r["filename"] for r in receipts.values()}) != len(receipts):
        raise ValueError("Receipt filenames must be unique")
    contract["base_publication"] = rows
    contract["amendments"] = amendments
    contract["receipts"] = receipts
    return contract


def explicit_source_path(overrides, key, record):
    path = overrides.get(key) or record.get("drive_path")
    if path is None:
        raise ValueError("An explicit path is required for " + record["filename"] +
                         ". Supply the reviewed export or use the complete reporting package; do not rerun experiments.")
    return no_symlinks(path)


def _check_bytes(content, record, label):
    if len(content) != record["bytes"]:
        raise ValueError("Pinned input size differs: " + label)
    actual = hashlib.sha256(content).hexdigest()
    if actual != record["sha256"]:
        raise ValueError("Pinned input checksum differs: " + label + ". Do not bypass this check.")
    return content


def _read_pinned(path, record):
    path = no_symlinks(path)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a regular input file: " + str(path))
    if info.st_size != record["bytes"]:
        raise ValueError("Pinned input size differs: " + str(path))
    with path.open("rb") as stream:
        content = stream.read(record["bytes"] + 1)
    return _check_bytes(content, record, str(path))


def _write_new(path, content):
    path = no_symlinks(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(content)


def _json_new(path, value):
    _write_new(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def stage_inputs(contract_path, *, mode="drive", base_publication_dir=None,
                 amendment_paths=None, receipt_paths=None, bundle_path=None):
    """Verify exact selected inputs and stage them in a new local directory.

    In bundle mode only contract-selected data members are read. Code and any
    alternate manifests present in a supplied bundle are never executed or used.
    There is no automatic fallback, broad Drive scan, retry, mount or remount.
    """
    contract = load_contract(contract_path)
    if mode not in ("drive", "uploaded_bundle"):
        raise ValueError("EVIDENCE_MODE must be 'drive' or 'uploaded_bundle'")
    amendment_paths = dict(amendment_paths or {})
    receipt_paths = dict(receipt_paths or {})
    if set(amendment_paths) - set(AMENDMENT_KEYS):
        raise ValueError("Unknown amendment path override")
    if set(receipt_paths) - set(contract["receipts"]):
        raise ValueError("Unknown receipt path override")
    local_root = Path(tempfile.mkdtemp(prefix="connect4_rq_verified_inputs_"))
    rows = []
    for record in contract["base_publication"]:
        rows.append(("base_publication/" + record["path"], record, "base", record["path"]))
    for key in AMENDMENT_KEYS:
        record = contract["amendments"][key]
        rows.append(("amendments/" + record["filename"], record, "amendment", key))
    for key, record in contract["receipts"].items():
        rows.append(("receipts/" + record["filename"], record, "receipt", key))

    selected = []
    protected_directories = []
    protected_files = []
    bundle = None
    try:
        if mode == "uploaded_bundle":
            if bundle_path is None:
                raise ValueError("Select the supplied reporting package explicitly")
            bundle_path = no_symlinks(bundle_path)
            protected_files.append(str(bundle_path))
            bundle = zipfile.ZipFile(bundle_path)
            info_list = bundle.infolist()
            if len(info_list) > MAX_BUNDLE_ENTRIES:
                raise ValueError("Unexpectedly large reporting bundle directory")
            names = [i.filename for i in info_list]
            if len(set(names)) != len(names):
                raise ValueError("Duplicate archive names are not accepted")
            members = {}
            for info in info_list:
                name = info.filename[:-1] if info.is_dir() else info.filename
                safe_relative(name)
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError("Bundle symlinks are not accepted")
                if info.flag_bits & 1:
                    raise ValueError("Encrypted bundle entries are not supported")
                members[info.filename] = info
        else:
            base_path = no_symlinks(base_publication_dir or contract["base_drive_path"])
            protected_directories.append(str(base_path))
            for key, record in contract["amendments"].items():
                path = explicit_source_path(amendment_paths, key, record)
                if key == "observations":
                    # A user upload may live directly in /content or MyDrive.
                    # Protect the file, not its broad unrelated parent tree.
                    protected_files.append(str(path))
                else:
                    protected_directories.append(str(path.parent))
            for key, record in contract["receipts"].items():
                protected_directories.append(str(no_symlinks(receipt_paths.get(key, record["drive_path"])).parent))

        print(f"Verifying {len(rows)} pinned reporting inputs; no original raw indexes or reusable-asset scan.", flush=True)
        for index, (relative, record, kind, key) in enumerate(rows, 1):
            if bundle is not None:
                member = "inputs/" + relative
                info = members.get(member)
                if info is None or info.is_dir():
                    raise FileNotFoundError("Reporting package is missing: " + member)
                if info.file_size != record["bytes"]:
                    raise ValueError("Pinned bundle member size differs: " + member)
                with bundle.open(info) as stream:
                    content = stream.read(record["bytes"] + 1)
                _check_bytes(content, record, member)
                source = str(bundle_path) + "::" + member
            else:
                if kind == "base":
                    path = base_path / safe_relative(key)
                elif kind == "amendment":
                    path = explicit_source_path(amendment_paths, key, record)
                else:
                    path = receipt_paths.get(key, record["drive_path"])
                content = _read_pinned(path, record)
                source = str(path)
            _write_new(local_root / safe_relative(relative), content)
            selected.append({"path": relative, "bytes": record["bytes"], "sha256": record["sha256"], "source": source})
            print(f"  {index}/{len(rows)} verified: {relative}", flush=True)
    finally:
        if bundle is not None:
            bundle.close()
    receipt = {
        "schema": VERSION, "input_mode": mode,
        "contract_sha256": digest(contract_path), "verified_members": selected,
        "scope": "Exact saved publication members and separately identified amendment reports only",
        "new_experiments": False, "raw_indexes_reaudited": False,
        "source_files_modified": False, "native_fidelity_certified": False,
    }
    _json_new(local_root / "INPUT_STAGING_RECEIPT.json", receipt)
    return {
        "base_publication_dir": str(local_root / "base_publication"),
        "starla_zip": str(local_root / "amendments" / contract["amendments"]["starla"]["filename"]),
        "native_zip": str(local_root / "amendments" / contract["amendments"]["native"]["filename"]),
        "muprl_zip": str(local_root / "amendments" / contract["amendments"]["muprl"]["filename"]),
        "observations_zip": str(local_root / "amendments" / contract["amendments"]["observations"]["filename"]),
        "staging_dir": str(local_root), "receipt": receipt,
        "protected_input_directories": sorted(set(protected_directories)),
        "protected_input_files": sorted(set(protected_files)),
    }


def verify_code_files(code_root, expected_files):
    code_root = no_symlinks(code_root)
    for name, record in expected_files.items():
        relative = safe_relative(name)
        if digest(code_root / relative) != record["sha256"]:
            raise ValueError("Reporting code changed after bootstrap: " + name)
    return True


def copy_reporting_code(code_root, local_output_dir, expected_files):
    """Preserve the exact code-only bootstrap beside new generated outputs."""
    verify_code_files(code_root, expected_files)
    local_output_dir = no_symlinks(local_output_dir)
    destination = local_output_dir / "revision_code"
    destination.mkdir(exist_ok=False)
    for name, record in expected_files.items():
        relative = safe_relative(name)
        source = no_symlinks(Path(code_root) / relative)
        content = source.read_bytes()
        if hashlib.sha256(content).hexdigest() != record["sha256"]:
            raise ValueError("Code changed while copying: " + name)
        _write_new(destination / relative, content)


def _output_inventory(local_output_dir):
    root = no_symlinks(local_output_dir)
    if not root.is_dir():
        raise FileNotFoundError("No local output directory: " + str(root))
    allowed_suffixes = {".pdf", ".json", ".csv", ".tsv", ".tex", ".svg", ".png", ".py", ".md", ".txt", ".ipynb"}
    forbidden_roots = {"inputs", "base_publication", "amendments", "raw_prefix", "extracted", "checkpoints", "source_snapshot"}
    rows = []
    for path in sorted(root.rglob("*")):
        no_symlinks(path)
        relative = path.relative_to(root)
        if "__pycache__" in relative.parts or path.suffix == ".pyc":
            continue
        if path.is_dir():
            continue
        if relative.parts[0] in forbidden_roots or path.suffix.lower() not in allowed_suffixes:
            raise ValueError("Unexpected input/archive/non-report file in outputs: " + str(relative))
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError("Output is not a regular file: " + str(path))
        rows.append({"path": relative.as_posix(), "bytes": path.stat().st_size, "sha256": digest(path)})
    if not rows:
        raise ValueError("No generated output files to publish")
    return rows


def _copy_stream_checked(source, target, expected):
    source, target = no_symlinks(source), no_symlinks(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    size = 0
    with source.open("rb") as reader, target.open("xb") as writer:
        for block in iter(lambda: reader.read(1024 * 1024), b""):
            writer.write(block)
            h.update(block)
            size += len(block)
    if size != expected["bytes"] or h.hexdigest() != expected["sha256"]:
        raise ValueError("Output source changed during publishing: " + str(source))
    if target.stat().st_size != expected["bytes"] or digest(target) != expected["sha256"]:
        raise ValueError("Published output read-back differs: " + str(target))


def _outputs_zip(root, rows):
    local_zip = Path(tempfile.mkdtemp(prefix="connect4_rq_outputs_zip_")) / "Connect4_RQ_Outputs.zip"
    with zipfile.ZipFile(local_zip, "x", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for row in rows:
            archive.write(no_symlinks(root / safe_relative(row["path"])), arcname=row["path"])
    with zipfile.ZipFile(local_zip) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != {row["path"] for row in rows}:
            raise ValueError("Outputs ZIP membership differs")
        for row in rows:
            info = archive.getinfo(row["path"])
            if info.file_size != row["bytes"]:
                raise ValueError("Outputs ZIP size differs: " + row["path"])
            h = hashlib.sha256()
            with archive.open(info) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            if h.hexdigest() != row["sha256"]:
                raise ValueError("Outputs ZIP checksum differs: " + row["path"])
    return local_zip


def publish_outputs(local_output_dir, output_parent, *, make_zip=True,
                    protected_input_directories=(), protected_input_files=()):
    """Publish only generated reporting outputs to a unique new directory.

    Originals and previous outputs are never rewritten. A failure preserves any
    partial new directory; no successful publication receipt is emitted early.
    """
    root = no_symlinks(local_output_dir)
    parent = no_symlinks(output_parent)
    if parent == Path("/") or root == parent or root.is_relative_to(parent) or parent.is_relative_to(root):
        raise ValueError("Use a separate, explicit output parent")
    for source_dir in protected_input_directories:
        source_dir = no_symlinks(source_dir)
        if parent == source_dir or parent.is_relative_to(source_dir):
            raise ValueError("Outputs cannot be written inside a selected evidence directory: " + str(parent))
    protected_files = [no_symlinks(p) for p in protected_input_files]
    for source in protected_files:
        if (source == root or source.is_relative_to(root) or root.is_relative_to(source)
                or parent == source or parent.is_relative_to(source)):
            raise ValueError("Reporting output overlaps a selected evidence file: " + str(source))
    rows = _output_inventory(root)
    local_zip = _outputs_zip(root, rows) if make_zip else None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = parent / ("connect4_rq_reporting_" + stamp + "_" + uuid.uuid4().hex[:8])
    for source in protected_files:
        if destination == source or destination.is_relative_to(source) or source.is_relative_to(destination):
            raise ValueError("New publication directory overlaps a selected evidence file")
    parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)
    print("Publishing new reporting outputs:", destination, flush=True)
    print("If publishing stops, keep this partial folder; no original results are changed.", flush=True)
    for i, row in enumerate(rows, 1):
        relative = safe_relative(row["path"])
        _copy_stream_checked(root / relative, destination / relative, row)
        if i % 10 == 0 or i == len(rows):
            print(f"  Published and read-back verified {i}/{len(rows)} files", flush=True)
    archive_result = None
    if local_zip is not None:
        zip_record = {"bytes": local_zip.stat().st_size, "sha256": digest(local_zip)}
        target = destination / local_zip.name
        _copy_stream_checked(local_zip, target, zip_record)
        archive_result = {"path": str(target), **zip_record, "verified_members": len(rows), "scope": "generated outputs plus reporting code; no raw experiment archive"}
    receipt = {
        "schema": VERSION, "status": "published_and_readback_verified",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "outputs": rows,
        "source_directory": str(root), "output_dir": str(destination),
        "archive": archive_result, "inputs_included": False,
        "source_results_modified": False, "new_experiments": False,
        "raw_indexes_reaudited": False, "complete_experimental_replication_claim": False,
        "receipt_excludes_itself": True,
    }
    receipt_path = destination / "PUBLISHED.json"
    _json_new(receipt_path, receipt)
    expected_receipt = (json.dumps(receipt, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if receipt_path.read_bytes() != expected_receipt:
        raise ValueError("Publication receipt read-back differs")
    return {"status": receipt["status"], "output_dir": str(destination), "archive": archive_result,
            "saved_files": len(rows), "receipt": str(receipt_path)}
