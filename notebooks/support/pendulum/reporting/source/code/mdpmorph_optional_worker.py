"""Optional exact-one-file MDPMorph enrichment; no experiments or source writes.

Install beside read_mdpmorph_heldout.py inside the pinned payload's code/.
The only accepted input is that payload's inputs/GUIDANCE_MORPH_CLOSURE.json.
Its bytes are checked against BUNDLE_MANIFEST.json before the original file is
opened once. All original-file I/O belongs inside the notebook's bounded child.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys


MAX_GUIDANCE_BYTES = 32 << 20
MAX_MANIFEST_BYTES = 8 << 20
MAX_SOURCE_BYTES = 8 << 20
INPUT_NAME = "GUIDANCE_MORPH_CLOSURE.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def strict_json(raw):
    def pairs(values):
        result = {}
        for key, value in values:
            require(key not in result, "Duplicate JSON key")
            result[key] = value
        return result

    def constant(value):
        raise ValueError("Nonfinite JSON constant: " + value)

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def bounded_local_read(path, bound):
    require(not path.is_symlink(), "Pinned local input cannot be a symlink")
    with path.open("rb") as stream:
        raw = stream.read(bound + 1)
    require(len(raw) <= bound, "Pinned local input exceeds byte bound")
    return raw


def load_pinned_guidance(input_path, payload_root):
    """Read only explicit local paths; the enclosing ZIP is pinned by notebook."""
    input_path, payload_root = Path(input_path), Path(payload_root)
    expected_path = payload_root / "inputs" / INPUT_NAME
    require(input_path.is_absolute() and input_path == expected_path,
            "Only the pinned payload's GUIDANCE_MORPH_CLOSURE.json is accepted")
    require("/content/drive" not in str(input_path), "Frozen input must be local")
    manifest_raw = bounded_local_read(payload_root / "BUNDLE_MANIFEST.json", MAX_MANIFEST_BYTES)
    manifest = strict_json(manifest_raw)
    entries = [r for r in manifest["files"] if r["path"] == "inputs/" + INPUT_NAME]
    require(len(entries) == 1, "Frozen guidance must occur exactly once in bundle manifest")
    raw = bounded_local_read(input_path, MAX_GUIDANCE_BYTES)
    input_sha = hashlib.sha256(raw).hexdigest()
    require(type(entries[0]["bytes"]) is int and len(raw) == entries[0]["bytes"] and
            input_sha == entries[0]["sha256"], "Frozen guidance checksum or size mismatch")
    return strict_json(raw), {"path": "inputs/" + INPUT_NAME, "bytes": len(raw),
                              "sha256": input_sha,
                              "bundle_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
                              "pin_scope": "Enclosing embedded bundle SHA-256 plus its member manifest"}


def read_exact_source_once(guidance, exact_source_path, verify_mdpmorph_bytes):
    source = exact_source_path(guidance)
    p = PurePosixPath(source)
    require(isinstance(source, str) and str(p) == source and p.is_absolute() and
            ".." not in p.parts and "\\" not in source and "\x00" not in source,
            "Unsafe exact source path")
    require(source.startswith("/content/drive/MyDrive/") and
            p.parent.name == "records" and p.name.endswith(".json.gz"),
            "Exact source must be the selected original Drive record chunk")
    # No exists/stat/listdir/glob calls on original directories. Exactly one
    # original file open, one bounded read, and descriptor-only size checks.
    with open(source, "rb") as stream:
        before = os.fstat(stream.fileno())
        require(stat.S_ISREG(before.st_mode) and 0 < before.st_size <= MAX_SOURCE_BYTES,
                "Original chunk is not a bounded regular file")
        raw = stream.read(MAX_SOURCE_BYTES)
        after = os.fstat(stream.fileno())
    require(len(raw) == before.st_size == after.st_size,
            "Original chunk size changed or read was incomplete")
    verified = verify_mdpmorph_bytes(raw, guidance)
    require(verified.get("status") == "VERIFIED_EXACT_SAVED_NOTE",
            "Byte verifier did not confirm the exact saved note")
    return verified, {"exact_source_path": source, "source_files_read": 1,
                      "source_bytes_read": len(raw), "source_read_calls": 1,
                      "source_directory_inventories": 0, "source_writes": 0,
                      "lock_operations": 0, "automatic_retry": False,
                      "snapshot_is_atomic": False,
                      "scope": "One pinned compressed chunk; not the complete source chain or new physical-trace replay"}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    payload_root = Path(__file__).resolve().parent.parent
    output = args.output
    require(output.is_absolute() and output.suffix == ".json" and not output.exists(),
            "Optional output must be a new absolute JSON path")
    resolved_output = output.resolve()
    require(not (Path("/content/drive") == resolved_output or Path("/content/drive") in resolved_output.parents),
            "Optional evidence output must remain local")
    require(payload_root not in resolved_output.parents and resolved_output != payload_root,
            "Optional evidence cannot modify the pinned payload")
    require(output.parent.is_dir() and not output.parent.is_symlink(),
            "Caller must create a new local report directory")
    report = {"version": "pets_mdpmorph_optional_worker_v1", "status": "FAILED",
              "main_publication_output_modified": False, "new_experiments_started": False,
              "source_writes": 0, "lock_operations": 0, "automatic_retry": False}
    try:
        guidance, pin = load_pinned_guidance(args.inputs, payload_root)
        report["frozen_input"] = pin
        from read_mdpmorph_heldout import exact_source_path, verify_mdpmorph_bytes
        evidence, read_scope = read_exact_source_once(guidance, exact_source_path, verify_mdpmorph_bytes)
        report.update(status="VERIFIED_EXACT_SAVED_NOTE", evidence=evidence, read_scope=read_scope)
    except Exception as error:
        report.update(error_type=type(error).__name__, error=str(error),
                      scientific_enrichment_completed=False)
    else:
        report["scientific_enrichment_completed"] = True
    with output.open("xb") as stream:
        stream.write(canonical(report) + b"\n")
    print(json.dumps({"status": report["status"], "local_report": str(output),
                      "main_report_unchanged": True, "automatic_retry": False}, indent=2), flush=True)
    return 0 if report["scientific_enrichment_completed"] else 2


if __name__ == "__main__":
    sys.exit(main())
