"""Small, immutable result batches suitable for a mounted Drive folder.

Each batch contains real executions and the matching algorithm/RNG state.
Only a complete, checksum-verified batch is a restart checkpoint.  A killed
runtime can require repeating the current unfinished batch, never earlier ones.
"""

import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    data = json_bytes(value)
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    if path.read_bytes() != data:
        raise OSError(f"Write verification failed: {path}")


def stable_seed(master_seed, *parts):
    key = json_bytes([int(master_seed), *parts])
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**32)


def runtime_information():
    packages = {}
    for name in ("numpy", "gymnasium", "scipy", "pandas", "matplotlib", "torch"):
        packages[name] = importlib.metadata.version(name)
    cpu_model = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu_model = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                          if line.startswith("model name")), cpu_model)
    hardware = {"machine": platform.machine(), "cpu": cpu_model, "cpu_count": os.cpu_count(),
                "threads": {key: os.environ.get(key) for key in
                            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
    return {"python": platform.python_version(), "packages": packages,
            "platform": platform.platform(), "hardware": hardware,
            "hardware_id": digest(hardware)}


def prepare_project(project, source_agent):
    """Copy original artifacts without importing or modifying the old agent code."""
    project, source_agent = Path(project), Path(source_agent)
    target = project / "agents/dynaq/taxi/original"
    if target.resolve() == source_agent.resolve() or source_agent.resolve() in target.resolve().parents:
        raise ValueError("The new agent folder must not be inside the source agent folder")
    if target.resolve() in source_agent.resolve().parents:
        raise ValueError("The source agent folder must not be inside the new agent folder")
    if not source_agent.is_dir():
        raise FileNotFoundError(f"Original agent folder not found: {source_agent}")
    if not (source_agent / "dynaq_q.npy").is_file():
        raise FileNotFoundError(f"dynaq_q.npy is missing from {source_agent}")
    for folder in ("notebooks", "agents/dynaq/taxi/original", "tasks/taxi", "configs",
                   "src", "results", "statistical_analysis", "artifacts", "docs"):
        (project / folder).mkdir(parents=True, exist_ok=True)
    copied = []
    for source in sorted(source_agent.rglob("*")):
        if source.is_symlink():
            raise ValueError(f"Resolve this symbolic link before copying: {source}")
        if not source.is_file():
            continue
        relative = source.relative_to(source_agent)
        destination = target / relative
        source_hash = file_hash(source)
        if destination.exists() and file_hash(destination) != source_hash:
            raise FileExistsError(f"A different artifact already exists: {destination}")
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + f".{uuid.uuid4().hex}.tmp")
            shutil.copy2(source, temporary)
            if file_hash(temporary) != source_hash:
                raise OSError(f"Agent copy failed verification: {temporary}")
            temporary.replace(destination)
        if file_hash(destination) != source_hash:
            raise OSError(f"Agent copy failed verification: {destination}")
        copied.append({"relative_path": str(relative), "sha256": source_hash,
                       "bytes": source.stat().st_size})
    inventory = {"source_folder": str(source_agent), "copied_folder": str(target),
                 "files": copied, "copied_at": utc_now(),
                 "historical_learned_model_verified": False,
                 "note": "File presence alone does not establish a learned model's provenance."}
    write_json(project / "artifacts/agent_inventory.json", inventory)
    return target


def freeze_manifest(path, definition):
    """Refuse to pool executions from changed code, checkpoint, or settings."""
    path = Path(path)
    fingerprint = digest(definition)
    if path.exists():
        existing = json.loads(path.read_text())
        if existing["fingerprint"] != fingerprint or existing["definition"] != definition:
            raise ValueError("Experiment definition changed. Choose a new STUDY_ID; do not overwrite results.")
        return existing
    if path.parent.exists() and any(path.parent.rglob("batch_*.json.gz")):
        raise ValueError("Existing results have no manifest; restore their original manifest first.")
    manifest = {"fingerprint": fingerprint, "created_at": utc_now(), "definition": definition}
    write_json(path, manifest)
    return manifest


class BatchJournal:
    def __init__(self, directory, identity):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        self.previous_hash = None
        self.next_index = 0
        self.last_state = None
        self.complete = False
        self.payloads = []
        self._read_existing()

    def _read_existing(self):
        expected_batch = 0
        for path in sorted(self.directory.glob("batch_*.json.gz")):
            try:
                envelope = json.loads(gzip.decompress(path.read_bytes()))
            except Exception as exc:
                raise ValueError(f"Damaged committed batch; preserve it for recovery: {path}") from exc
            payload = envelope["payload"]
            if payload.get("schema_version") != 1:
                raise ValueError(f"Unsupported batch schema: {path}")
            actual_hash = digest(payload)
            if envelope["sha256"] != actual_hash:
                raise ValueError(f"Batch checksum mismatch: {path}")
            if payload["identity"] != self.identity or payload["batch_index"] != expected_batch:
                raise ValueError(f"Foreign, duplicate, or missing batch: {path}")
            if payload["previous_hash"] != self.previous_hash or payload["start_index"] != self.next_index:
                raise ValueError(f"Broken checkpoint chain: {path}")
            for offset, event in enumerate(payload["events"]):
                if event["execution_index"] != self.next_index + offset:
                    raise ValueError(f"Noncontiguous event index: {path}")
            if self.complete:
                raise ValueError("Records were appended after native completion")
            self.next_index += len(payload["events"])
            if payload["end_index"] != self.next_index:
                raise ValueError(f"Wrong checkpoint boundary: {path}")
            self.previous_hash = actual_hash
            self.last_state = payload["method_state"]
            self.complete = payload["complete"]
            self.payloads.append(payload)
            expected_batch += 1

    def commit(self, events, method_state, complete, stop_reason, session_id, hardware_id):
        if self.complete:
            raise ValueError("Cannot append to a completed run")
        for offset, event in enumerate(events):
            if event["execution_index"] != self.next_index + offset:
                raise ValueError("Attempt to commit duplicated or missing executions")
        payload = {"schema_version": 1, "identity": self.identity,
                   "batch_index": len(self.payloads), "previous_hash": self.previous_hash,
                   "start_index": self.next_index, "end_index": self.next_index + len(events),
                   "events": events, "method_state": method_state,
                   "complete": bool(complete), "stop_reason": stop_reason,
                   "session_id": session_id, "hardware_id": hardware_id,
                   "committed_at": utc_now()}
        payload = json.loads(json_bytes(payload))
        content_hash = digest(payload)
        envelope = {"sha256": content_hash, "payload": payload}
        data = gzip.compress(json_bytes(envelope), compresslevel=5, mtime=0)
        name = f"batch_{len(self.payloads):05d}_{content_hash[:16]}.json.gz"
        destination = self.directory / name
        # Different writers produce different names; the reader detects a fork.
        temporary = self.directory / (name + f".{uuid.uuid4().hex}.tmp")
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.rename(destination)
        if destination.read_bytes() != data:
            raise OSError(f"Checkpoint verification failed: {destination}")
        self.next_index = payload["end_index"]
        self.last_state = method_state
        self.complete = bool(complete)
        self.previous_hash = content_hash
        self.payloads.append(payload)
        return destination

    def events(self):
        return [event for payload in self.payloads for event in payload["events"]]
