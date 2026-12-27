"""Typed CSV transport for the saved Connect4 reporting inputs."""

import copy
import csv
import hashlib
import json
from pathlib import Path

csv.field_size_limit(256 * 1024 * 1024)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Store:
    def __init__(self, directory, writing=False):
        self.directory = Path(directory)
        self.writing = writing
        if writing:
            self.directory.mkdir(parents=True, exist_ok=False)
            self.entries = {}
        else:
            self.entries = json.loads((self.directory / "schema.json").read_text())["objects"]

    def put(self, name, value):
        if not self.writing or name in self.entries:
            raise ValueError("Duplicate or read-only CSV object")
        if isinstance(value, dict):
            kind, rows = "dict", [value]
        elif isinstance(value, list) and all(isinstance(row, dict) for row in value):
            kind, rows = "records", value
        elif isinstance(value, list):
            kind, rows = "list", [{"value": item} for item in value]
        else:
            kind, rows = "scalar", [{"value": value}]
        relative = name + ".csv"
        path = self.directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(key for row in rows for key in row)) or ["__empty__"]
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: canonical(item) for key, item in row.items()} for row in rows)
        self.entries[name] = {"path": relative, "kind": kind, "rows": len(rows),
                              "sha256": sha(path), "canonical_sha256": digest(value)}
        if canonical(self.get(name)) != canonical(value):
            raise ValueError("CSV export changed an input object: " + name)

    def get(self, name):
        entry = self.entries[name]
        path = self.directory / entry["path"]
        if sha(path) != entry["sha256"]:
            raise ValueError("CSV integrity mismatch: " + str(path))
        with path.open(encoding="utf-8", newline="") as stream:
            rows = [{key: json.loads(value) for key, value in row.items() if value != ""}
                    for row in csv.DictReader(stream)]
        if len(rows) != entry["rows"]:
            raise ValueError("CSV row count differs")
        if entry["kind"] == "dict":
            result = rows[0]
        elif entry["kind"] == "scalar":
            result = rows[0]["value"]
        elif entry["kind"] == "list":
            result = [row["value"] for row in rows]
        else:
            result = rows
        if digest(result) != entry["canonical_sha256"]:
            raise ValueError("CSV canonical object differs: " + name)
        return result

    def finish(self):
        value = {"format": "connect4_typed_csv_objects_v1",
                 "encoding": "Nonempty cells contain JSON values. Empty cells mean an absent key; null, false and zero remain distinct.",
                 "objects": self.entries}
        (self.directory / "schema.json").write_text(json.dumps(value, indent=2) + "\n")


class ArchiveView:
    """Read a CSV view verified against the original reporting ZIP at export."""

    def __init__(self, kind, documents, receipt):
        self.kind = kind
        self.documents = documents
        self.receipt = receipt
        self.consumed = {}

    def read_json(self, name):
        result = self.documents[name]
        self.consumed[name] = self.receipt["members"][name]["original_bytes"]
        return copy.deepcopy(result)

    def provenance(self):
        original = self.receipt["provenance"]
        return {**original, "consumed_json": self.consumed.copy(),
                "verification_scope": "Original ZIP identity verified at CSV export; this execution verifies CSV hashes and retained record identities, not original ZIP bytes.",
                "original_archive_reread_this_execution": False}

    def close(self):
        pass
