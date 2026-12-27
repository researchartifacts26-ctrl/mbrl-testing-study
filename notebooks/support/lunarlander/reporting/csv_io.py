"""Typed CSV transport for the saved LunarLander reporting inputs."""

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
            writer.writerows({key: json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                              for key, item in row.items()} for row in rows)
        self.entries[name] = {"path": relative, "kind": kind, "rows": len(rows),
                              "sha256": sha(path), "canonical_sha256": digest(value)}
        if canonical(self.get(name)) != canonical(value):
            raise ValueError("CSV export changed an input object: " + name)

    def get(self, name):
        entry = self.entries[name]
        rows = []
        for part in entry.get("files", [entry]):
            path = self.directory / part["path"]
            if sha(path) != part["sha256"]:
                raise ValueError("CSV integrity mismatch: " + str(path))
            with path.open(encoding="utf-8", newline="") as stream:
                batch = [{key: json.loads(value) for key, value in row.items() if value != ""}
                         for row in csv.DictReader(stream)]
            if len(batch) != part["rows"]:
                raise ValueError("CSV shard row count differs: " + str(path))
            rows.extend(batch)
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
        value = {"format": "lunarlander_typed_csv_objects_v1",
                 "encoding": "Nonempty cells contain JSON values. Empty cells mean an absent key; null, false and zero remain distinct.",
                 "objects": self.entries}
        (self.directory / "schema.json").write_text(json.dumps(value, indent=2) + "\n")
