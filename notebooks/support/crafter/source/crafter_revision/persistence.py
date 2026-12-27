"""Immutable commits, cheap monitoring, disjoint ownership and exact-key recovery.

Drive is not a cross-account locking service. Each deterministic job has one
declared owner. Concurrent conflicting histories are rejected, never merged by
last-write-wins. Completed results are durable before algorithm advancement.
"""
from __future__ import annotations

import contextlib
import gzip
import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path

from .util import EvidenceError, atomic_bytes, digest, file_hash, json_bytes, now, plain, read_json, write_json

_VERIFIED_ARTIFACT_FILES = set()


class Heartbeat:
    def __init__(self, path, *, interval=30, initial=None):
        self.path = Path(path)
        self.interval = min(60, max(1, float(interval)))
        self.started = time.monotonic()
        self.fields = dict(initial or {})
        self.fields.update(liveness=True, progress_updates=0, last_progress_at=None)
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None

    def update(self, **fields):
        with self.lock:
            old = self.fields.copy()
            self.fields.update(plain(fields))
            # Timer/liveness alone does not imply scientific progress.
            changed = any(k in fields and fields[k] != old.get(k) for k in
                          ("completed_steps", "completed_episodes", "optimizer_updates", "bytes_copied",
                           "bytes_verified", "phase", "framework", "condition", "last_durable_commit"))
            if changed:
                self.fields["progress_updates"] += 1
                self.fields["last_progress_at"] = now()

    __call__ = update

    def publish(self, *, print_line=True):
        with self.lock:
            payload = {**self.fields, "heartbeat_at": now(),
                       "invocation_elapsed_seconds": time.monotonic() - self.started}
        write_json(self.path, payload)
        if print_line:
            keys = ("task", "phase", "framework", "condition", "tester_rep", "training_block",
                    "completed_episodes", "completed_steps", "optimizer_updates", "reused", "new_work",
                    "last_durable_commit", "eta_seconds_range")
            summary = " | ".join(f"{k}={payload[k]}" for k in keys if k in payload)
            print(f"[{payload['heartbeat_at']}] alive | {summary} | elapsed={payload['invocation_elapsed_seconds']:.1f}s", flush=True)
        return payload

    def _loop(self):
        while not self.stop_event.wait(self.interval):
            try:
                self.publish()
            except Exception as exc:
                print(f"Heartbeat persistence error: {type(exc).__name__}: {exc}", flush=True)

    def __enter__(self):
        self.publish()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="crafter-progress")
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2)
        self.update(liveness=False, phase="stopped" if exc else self.fields.get("phase", "finished"))
        self.publish()


class CostLedger:
    """Exclusive scopes; parent wall time is reported, never added to its children."""
    def __init__(self):
        self.totals = {}
        self.current = "tester_overhead"
        self.last = time.perf_counter()
        self.started = self.last
        self.stack = []

    def _tick(self):
        t = time.perf_counter()
        self.totals[self.current] = self.totals.get(self.current, 0.0) + t - self.last
        self.last = t

    @contextlib.contextmanager
    def scope(self, name):
        self._tick()
        self.stack.append(self.current)
        self.current = name
        try:
            yield
        finally:
            self._tick()
            self.current = self.stack.pop()

    def snapshot(self):
        self._tick()
        return {"exclusive_seconds": dict(self.totals),
                "inclusive_elapsed_seconds": time.perf_counter() - self.started,
                "summation_rule": "sum exclusive scopes only; inclusive total is not another component"}


class Journal:
    """A chain of immutable commits with a small current/previous head.

    Atomic publication order: trace/data -> immutable commit -> HEAD. On restart,
    orphan commits newer than HEAD are discovered by the next deterministic index
    and adopted only if their previous hash and identity match. Orphan .partial
    files are never counted as completed evidence.
    """
    def __init__(self, directory, identity, *, read_only=False):
        self.directory = Path(directory)
        self.identity = plain(identity)
        self.identity_id = digest(identity)
        self.read_only = read_only
        self.index, self.head_hash = 0, None
        self.records, self.requests, self.decisions = [], {}, []
        self.attempts = {}
        self.state, self.rng_state, self.status = {}, None, "new"
        self.sessions = {}
        if not read_only:
            self.directory.mkdir(parents=True, exist_ok=True)
        self._recover()

    def _commit_path(self, index):
        # Two-level layout keeps Drive folders under a few thousand items.
        return self.directory / "commits" / f"{index // 1000:04d}" / f"{index:08d}.json.gz"

    def _read_commit(self, index):
        path = self._commit_path(index)
        raw = json.loads(gzip.decompress(path.read_bytes()))
        payload = raw["payload"]
        if digest(payload) != raw["sha256"]:
            raise EvidenceError(f"Damaged committed evidence: {path}")
        if payload["identity_id"] != self.identity_id or payload["previous"] != self.head_hash:
            raise EvidenceError(f"Conflicting journal identity/chain: {path}")
        if payload["index"] != index:
            raise EvidenceError("Out-of-order immutable journal")
        self._apply(payload)
        self.index, self.head_hash = index + 1, raw["sha256"]
        return raw

    def _recover(self):
        head_path = self.directory / "HEAD.json"
        if not head_path.exists():
            if self._commit_path(0).exists():
                while self._commit_path(self.index).exists():
                    self._read_commit(self.index)
                if not self.read_only:
                    self._publish_head()
            return
        head = read_json(head_path)
        if head["identity_id"] != self.identity_id:
            raise EvidenceError("Refusing an incompatible resume; existing evidence remains untouched")
        self._restore_snapshot(head)
        for index in range(self.index, head["next_index"]):
            self._read_commit(index)
        if self.head_hash != head["sha256"]:
            raise EvidenceError("Head hash does not match committed chain")
        while self._commit_path(self.index).exists():
            self._read_commit(self.index)
        if self.index != head["next_index"] and not self.read_only:
            self._publish_head()

    def _restore_snapshot(self, head):
        """Verify the same chain from one compact file instead of many Drive reads."""
        pointers = [self.directory / 'SNAPSHOT.json', self.directory / 'SNAPSHOT.previous.json']
        errors = []
        for pointer in pointers:
            if not pointer.exists():
                continue
            try:
                reference = read_json(pointer)
                if reference['identity_id'] != self.identity_id:
                    raise EvidenceError('Journal snapshot belongs to another identity')
                if reference['next_index'] > head['next_index']:
                    continue
                relative = Path(reference['path'])
                if relative.is_absolute() or '..' in relative.parts or relative.parts[0] != 'snapshots':
                    raise EvidenceError('Unsafe journal snapshot path')
                packed = (self.directory / relative).read_bytes()
                import hashlib
                if hashlib.sha256(packed).hexdigest() != reference['file_sha256']:
                    raise EvidenceError('Journal snapshot checksum mismatch')
                records = json.loads(gzip.decompress(packed))['records']
                if len(records) != reference['next_index']:
                    raise EvidenceError('Journal snapshot count mismatch')
                previous = None
                for index, payload in enumerate(records):
                    if (payload['identity_id'] != self.identity_id or payload['index'] != index or
                            payload['previous'] != previous):
                        raise EvidenceError('Journal snapshot chain mismatch')
                    previous = digest(payload)
                if previous != reference['head_sha256']:
                    raise EvidenceError('Journal snapshot terminal hash mismatch')
                if reference['next_index'] == head['next_index'] and previous != head['sha256']:
                    raise EvidenceError('Journal snapshot conflicts with its committed head')
                for payload in records:
                    self._apply(payload)
                self.index, self.head_hash = len(records), previous
                self.snapshot_recovery = {'used': True, 'records': len(records),
                                          'fallback_errors': errors, 'path': str(relative)}
                return
            except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, EvidenceError) as exc:
                # Snapshots are acceleration copies. The immutable raw chain is
                # authoritative and remains available if both copies are lost.
                errors.append(f'{pointer.name}: {type(exc).__name__}: {exc}')
        self.snapshot_recovery = {'used': False, 'records': 0, 'fallback_errors': errors}

    def publish_snapshot(self):
        """Keep two verified compact recovery copies; never delete raw commits."""
        if self.read_only:
            raise EvidenceError('Read-only analysis cannot publish a journal snapshot')
        if not self.index:
            return None
        head_path = self.directory / 'HEAD.json'
        head = read_json(head_path)
        if head['next_index'] != self.index or head['sha256'] != self.head_hash:
            raise EvidenceError('Concurrent owner changed the journal before snapshot publication')
        import hashlib
        packed = gzip.compress(json_bytes({'records': self.records}), mtime=0)
        relative = Path('snapshots') / f'{self.index:08d}_{self.head_hash[:16]}.json.gz'
        atomic_bytes(self.directory / relative, packed, immutable=True)
        value = {'identity_id': self.identity_id, 'next_index': self.index, 'head_sha256': self.head_hash,
                 'file_sha256': hashlib.sha256(packed).hexdigest(), 'path': str(relative),
                 'role': 'verified_compact_copy_of_immutable_raw_commits'}
        pointer = self.directory / 'SNAPSHOT.json'
        previous = self.directory / 'SNAPSHOT.previous.json'
        candidates = []
        for old_pointer in (pointer, previous):
            try:
                old_value = read_json(old_pointer)
                old_index = old_value['next_index']
                old_path = Path(old_value['path'])
                if (old_value['identity_id'] != self.identity_id or not 0 < old_index < self.index or
                    old_path.is_absolute() or '..' in old_path.parts or old_path.parts[0] != 'snapshots' or
                    old_value['head_sha256'] != digest(self.records[old_index - 1])):
                    continue
                if file_hash(self.directory / old_path) == old_value['file_sha256']:
                    candidates.append(old_value)
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                # A corrupt acceleration pointer must not prevent recovery
                # from the verified previous snapshot or intact raw chain.
                continue
        previous_value = max(candidates, key=lambda r: r['next_index'], default=None)
        if previous_value is not None:
            write_json(previous, previous_value)
        elif previous.exists():
            previous.unlink()
        write_json(pointer, value)
        keep = {str(relative)}
        if previous_value is not None:
            keep.add(previous_value['path'])
        for old in (self.directory / 'snapshots').glob('*.json.gz'):
            if str(old.relative_to(self.directory)) not in keep:
                old.unlink()
        return value

    def _apply(self, payload):
        kind, data = payload["kind"], payload["data"]
        # A review needs outcomes and the latest state, not every historical
        # copy of a growing adaptive archive. Writers retain records to create
        # compact recovery snapshots; readers still verify every chain hash.
        if not self.read_only:
            self.records.append(payload)
        if kind == "episode":
            key = data["request_key"]
            if key in self.requests and digest(self.requests[key]) != digest(data):
                raise EvidenceError(f"Conflicting repeated request {key}")
            self.requests[key] = data
            if data.get("attempt_id") in self.attempts:
                self.attempts[data["attempt_id"]]["completed"] = True
        elif kind == "execution_started":
            self.attempts[data["attempt_id"]] = {**data, "completed": False}
        elif kind == "interruption":
            if data["attempt_id"] in self.attempts:
                self.attempts[data["attempt_id"]].update(interrupted=True, recovery_evidence=data)
        elif kind == "checkpoint":
            self.state, self.rng_state = data["state"], data["rng_state"]
            self.status = data.get("status", self.status)
        elif kind == "decision":
            self.decisions.append(data)
        elif kind == "status":
            self.status = data["status"]
        elif kind == "session":
            self.sessions[data["session_id"]] = data

    def _publish_head(self):
        path = self.directory / "HEAD.json"
        if path.exists():
            atomic_bytes(self.directory / "HEAD.previous.json", path.read_bytes())
        write_json(path, {"identity_id": self.identity_id, "identity": self.identity,
                          "next_index": self.index, "sha256": self.head_hash,
                          "status": self.status, "updated_at": now(),
                          "episode_count": len(self.requests), "decision_count": len(self.decisions)})

    def append(self, kind, data):
        if self.read_only:
            raise EvidenceError("Read-only analysis cannot append experiment evidence")
        # Detect a changed head from an incorrectly launched concurrent owner.
        path = self.directory / "HEAD.json"
        if path.exists():
            head = read_json(path)
            if head["next_index"] != self.index or head["sha256"] != self.head_hash:
                raise EvidenceError("Concurrent worker conflict. Stop duplicate owners; do not overwrite histories")
        payload = {"schema_version": 1, "identity_id": self.identity_id,
                   "index": self.index, "previous": self.head_hash,
                   "kind": kind, "created_at": now(), "data": plain(data)}
        envelope = {"payload": payload, "sha256": digest(payload)}
        encoded = gzip.compress(json_bytes(envelope), mtime=0)
        atomic_bytes(self._commit_path(self.index), encoded, immutable=True)
        self._apply(payload)
        self.index += 1
        self.head_hash = envelope["sha256"]
        self._publish_head()
        return self.head_hash

    def checkpoint(self, state, rng_state, *, status=None):
        return self.append("checkpoint", {"state": state, "rng_state": rng_state,
                                           "status": status or self.status})

    def interrupted_sessions(self):
        return [r for r in self.sessions.values() if not r.get("closed", False)]


class ArtifactStore:
    """No framework name in shared scientific identities unless it changes work."""
    def __init__(self, root, *, cost=None, heartbeat=None):
        self.root = Path(root)
        self.cost = cost
        self.heartbeat = heartbeat

    def prepare(self, kind, identity, builder):
        asset_id = digest({"kind": kind, "identity": identity})
        target = self.root / kind / asset_id
        manifest = target / "artifact_manifest.json"
        if manifest.exists():
            value = read_json(manifest)
            if value["artifact_id"] != asset_id or value["identity"] != plain(identity):
                raise EvidenceError("Incompatible prepared artifact manifest")
            for item in value["files"]:
                p = target / item["path"]
                if not p.is_file() or p.stat().st_size != item["size_bytes"]:
                    raise EvidenceError("Prepared artifact is missing or changed")
                stat = p.stat()
                signature = (str(p.resolve()), stat.st_size, stat.st_mtime_ns, item["sha256"])
                if signature not in _VERIFIED_ARTIFACT_FILES:
                    if file_hash(p, self.heartbeat) != item["sha256"]:
                        raise EvidenceError("Prepared artifact content checksum mismatch")
                    _VERIFIED_ARTIFACT_FILES.add(signature)
            return {**value, "path": str(target), "manifest_path": str(manifest), "reused": True}
        temporary = target.with_name(asset_id + f".{uuid.uuid4().hex}.building")
        temporary.mkdir(parents=True, exist_ok=False)
        if self.heartbeat:
            self.heartbeat(phase="preparing_" + kind, artifact_id=asset_id, reused=False)
        started = time.monotonic()
        metadata = builder(temporary)
        files = [{"path": str(p.relative_to(temporary)), "size_bytes": p.stat().st_size,
                  "sha256": file_hash(p, self.heartbeat)}
                 for p in sorted(temporary.rglob("*")) if p.is_file()]
        if not files:
            raise EvidenceError("A prepared artifact builder produced no files")
        value = {"artifact_id": asset_id, "kind": kind, "identity": plain(identity),
                 "files": files, "builder_metadata": plain(metadata), "created_at": now(),
                 "preparation_seconds": time.monotonic() - started}
        write_json(temporary / "artifact_manifest.json", value, immutable=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise EvidenceError("A second worker prepared the same artifact. Use disjoint owners and verified export import")
        os.replace(temporary, target)
        return {**value, "path": str(target), "manifest_path": str(manifest), "reused": False}


def ownership(job_id, worker_index, worker_count):
    return int(digest(job_id)[:16], 16) % int(worker_count) == int(worker_index)


def export_completed_runs(config, export_dir, *, reps=None, frameworks=None):
    """Export completed raw results for read-only cross-account aggregation.

    Native learner/replay weights and mutable jobs are deliberately outside this
    result-merge format. They retain separate native asset identities. Stop the
    owner before export; a changed source head aborts publication.
    """
    from .config import paths
    pp = paths(config)
    output = Path(export_dir)
    if output.exists():
        raise EvidenceError("Choose a new immutable completed-result export directory")
    selected_reps = sorted(set(reps or config["repetitions"]))
    if not set(selected_reps).issubset(config["repetitions"]):
        raise EvidenceError("Export includes an unplanned repetition")
    framework_set = None if frameworks is None else set(frameworks)
    completed_statuses = {"completed", "budget_exhausted", "scientifically_inapplicable", "not_applicable"}
    sources, heads, runs = {}, {}, []
    for rep in selected_reps:
        for head_path in sorted((pp["runs"] / f"rep_{rep:02d}").glob("*/HEAD.json")):
            head = read_json(head_path)
            if framework_set is not None and head["identity"]["framework"] not in framework_set:
                continue
            journal = Journal(head_path.parent, head["identity"], read_only=True)
            if journal.status not in completed_statuses:
                continue
            if journal.head_hash != head["sha256"]:
                raise EvidenceError("Recover an unpublished result head before exporting")
            if journal.sessions and not list(journal.sessions.values())[-1].get("closed"):
                raise EvidenceError("A completed export still has an active last invocation; finish recovery first")
            heads[head_path] = head_path.read_bytes()
            runs.append({"run_id": journal.identity_id, "head_hash": journal.head_hash,
                         "identity": journal.identity, "status": journal.status})
            for path in head_path.parent.rglob("*"):
                if path.is_file() and (path.name == 'HEAD.json' or path.suffix in ('.gz', '.npz', '.json')):
                    if path.name in ('active_attempt.json', 'HEAD.previous.json') or '.partial' in path.name:
                        continue
                    sources[str(path.relative_to(pp["task"]))] = path
            validation_dir = pp["artifacts"] / 'discovery_validation' / journal.identity_id
            for name in ('validation_manifest.json', 'validation_partial.json'):
                path = validation_dir / name
                if path.is_file():
                    sources[str(path.relative_to(pp["task"]))] = path
    if not runs:
        raise EvidenceError("No completed immutable result histories match the export selectors")
    # Only small independent-truth summaries are needed to aggregate results.
    for path in (pp["artifacts"] / 'fault_validation').glob('*/validation_manifest.json'):
        sources[str(path.relative_to(pp["task"]))] = path
    output.mkdir(parents=True, exist_ok=False)
    items = []
    for relative, source in sorted(sources.items()):
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = file_hash(source)
        shutil.copy2(source, target)
        if file_hash(target) != expected:
            raise EvidenceError("Completed-result export copy failed verification")
        items.append({"path": relative, "sha256": expected, "size_bytes": target.stat().st_size})
    if any(path.read_bytes() != original for path, original in heads.items()):
        raise EvidenceError("An owner changed a run during export; no completed manifest was published")
    study_path = pp["metadata"] / 'study_manifest.json'
    study = read_json(study_path) if study_path.exists() else None
    manifest = {"schema_version": 1, "immutable_completed_export": True,
                "export_kind": "completed_raw_results_for_aggregation", "study_id": config["study_id"],
                "subject_id": config["subject_id"], "study_manifest": study, "runs": runs,
                "files": items, "excluded": ["live_mutable_jobs", "native_learner_and_replay_weights",
                                               "shared_tester_fit_weights_and_external_source_artifacts"],
                "recovery_scope": "completed_result_merge_only; not a native training migration"}
    manifest["export_id"] = digest(manifest)
    write_json(output / 'export_manifest.json', manifest, immutable=True)
    return {"export_id": manifest["export_id"], "directory": str(output),
            "run_count": len(runs), "file_count": len(items)}


def import_completed_export(export_dir, destination):
    """Merge only immutable complete exports, with IDs/hashes; no live Drive locks."""
    export_dir, destination = Path(export_dir), Path(destination)
    manifest = read_json(export_dir / "export_manifest.json")
    if not manifest.get("immutable_completed_export"):
        raise EvidenceError("Only completed immutable exports may be merged")
    payload = {k: v for k, v in manifest.items() if k != 'export_id'}
    if digest(payload) != manifest.get('export_id'):
        raise EvidenceError("Completed-export manifest identity mismatch")
    incoming_study = manifest.get('study_manifest')
    study_path = destination / 'metadata/study_manifest.json'
    if study_path.exists() and incoming_study is not None and read_json(study_path) != incoming_study:
        raise EvidenceError("Completed export belongs to a different frozen study")
    verified = []
    for item in manifest["files"]:
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise EvidenceError("Unsafe export path")
        source, target = export_dir / relative, destination / relative
        if file_hash(source) != item["sha256"]:
            raise EvidenceError("Export hash mismatch")
        if target.exists():
            if file_hash(target) != item["sha256"]:
                raise EvidenceError(f"Conflicting exported history: {relative}")
        verified.append((source, target, item))
    # Verify the whole bundle and all conflicts before changing the destination.
    # Publish each HEAD only after its trace and commit files are durable.
    for source, target, item in sorted(verified, key=lambda row: row[1].name == 'HEAD.json'):
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + '.' + uuid.uuid4().hex + '.partial')
            shutil.copy2(source, temporary)
            if file_hash(temporary) != item["sha256"]:
                raise EvidenceError("Imported result copy failed verification")
            os.replace(temporary, target)
    if incoming_study is not None and not study_path.exists():
        write_json(study_path, incoming_study, immutable=True)
    return {"imported_export_id": manifest["export_id"], "file_count": len(manifest["files"])}
