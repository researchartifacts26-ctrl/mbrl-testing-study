"""Compare regenerated Taxi outputs with the saved publication hashes."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(output_dir, manifest=None):
    output_dir = Path(output_dir).resolve()
    manifest = Path(manifest) if manifest else Path(__file__).with_name(
        "publication_reference_sha256.json")
    reference = json.loads(manifest.read_text(encoding="utf-8"))
    checks = []
    for row in reference["files"]:
        path = output_dir / row["path"]
        actual = sha256(path) if path.is_file() else None
        checks.append({"file": row["path"], "kind": row["kind"],
                       "status": "match" if actual == row["sha256"] else
                                 "missing" if actual is None else "mismatch",
                       "expected_sha256": row["sha256"], "actual_sha256": actual})
    definition = reference["figure_definitions"]
    path = output_dir / definition["path"]
    actual = None
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode("utf-8")
        actual = hashlib.sha256(encoded).hexdigest()
    checks.append({"file": definition["path"], "kind": "figure_definitions",
                   "status": "match" if actual == definition["sha256"] else
                             "missing" if actual is None else "mismatch",
                   "expected_sha256": definition["sha256"], "actual_sha256": actual})
    data_match = all(row["status"] == "match" for row in checks
                     if row["kind"] != "rendered_figure")
    render_match = all(row["status"] == "match" for row in checks
                       if row["kind"] == "rendered_figure")
    return {"status": "match" if data_match and render_match else
                      "data_match_rendering_differs" if data_match else "mismatch",
            "target": reference["target"], "data_and_definitions_match": data_match,
            "rendered_files_match": render_match,
            "counts": dict(Counter(row["kind"] for row in checks)), "checks": checks,
            "comparison": "Exact saved-file hashes and canonical figure-definition hash",
            "experiments_executed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--validation-path", type=Path)
    args = parser.parse_args()
    result = check(args.output_dir, args.manifest)
    if args.validation_path:
        args.validation_path.parent.mkdir(parents=True, exist_ok=True)
        args.validation_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in
                     ("status", "data_and_definitions_match", "rendered_files_match", "counts")}, indent=2))
    return 0 if result["status"] == "match" else 1


if __name__ == "__main__":
    raise SystemExit(main())
