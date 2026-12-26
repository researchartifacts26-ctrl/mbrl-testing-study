"""Immutable events + small commit head, previous head, and exact replay cursor.

Only a single assigned worker writes a unit. Drive filesystem locks are not used
as a substitute for ownership. An interrupted Box2D episode is restarted from
its recorded episode seed; completed journaled episodes are replayed as evidence.
"""
from __future__ import annotations
import os
import time
import uuid
import copy
from collections import OrderedDict
from pathlib import Path
from .io import IntegrityError, atomic_bytes, digest, load_envelope, save_envelope


class UnitStore:
    def __init__(self, root, identity, readonly=False):
        self.root = Path(root)
        self.identity = identity
        self.readonly = readonly
        self.head_path = self.root / "commit.json.gz"
        self.previous_path = self.root / "commit.previous.json.gz"
        self._read_cache = OrderedDict()
        self._read_cache_limit = 16
        self._last_valid_head = None
        if self.head_path.exists() or self.previous_path.exists():
            recovery_reason = None
            try:
                self.head = load_envelope(self.head_path)
            except Exception as exc:
                if not self.previous_path.exists():
                    raise IntegrityError(f"No valid recovery head: {self.root}") from exc
                self.head = load_envelope(self.previous_path)
                recovery_reason = f"{type(exc).__name__}: {exc}"
            if digest(self.head["identity"]) != digest(identity):
                raise IntegrityError(f"Incompatible resume: {self.root}; preserve it and use a new study ID")
            self.verify(deep=False)
            # Keep the last VERIFIED payload in memory. Never copy a corrupt or
            # missing current head over the only valid previous checkpoint.
            self._last_valid_head = copy.deepcopy(self.head)
            if recovery_reason is not None:
                self.head["recovered_previous_head"] = True
                self.head["head_recovery_reason"] = recovery_reason
        else:
            if readonly:
                raise FileNotFoundError(self.head_path)
            if (self.root / "events").exists() or (self.root / "states").exists():
                raise IntegrityError(f"Evidence exists without a valid current/previous commit head: {self.root}; refusing a new empty history")
            self.root.mkdir(parents=True, exist_ok=True)
            self.head = {"identity": identity, "events": [], "generation": 0,
                         "algorithm_state": None, "algorithm_cursor": 0,
                         "rng_state": None, "complete": False, "summary": None,
                         "timing_segments": [], "invocations": [], "created_at": time.time()}
            self._save_head()

    def _save_head(self):
        if self.readonly:
            raise PermissionError("Read-only evidence reader cannot mutate progress")
        if self._last_valid_head is not None:
            save_envelope(self.previous_path, self._last_valid_head)
        self.head["generation"] += 1
        self.head["committed_at"] = time.time()
        save_envelope(self.head_path, self.head)
        self._last_valid_head = copy.deepcopy(self.head)

    def _state_payload(self):
        ref = self.head.get("algorithm_state")
        cursor = self.head.get("algorithm_cursor", 0)
        if not isinstance(cursor, int) or isinstance(cursor, bool) or not 0 <= cursor <= len(self.head["events"]):
            raise IntegrityError("Invalid algorithm checkpoint cursor")
        if not ref:
            if cursor != 0 or self.head.get("rng_state") is not None:
                raise IntegrityError("Algorithm cursor/RNG exists without a committed state payload")
            return None
        relative = Path(ref)
        if relative.is_absolute() or ".." in relative.parts:
            raise IntegrityError("Algorithm checkpoint reference escapes its unit")
        payload = load_envelope(self.root / relative)
        expected_prefix = self.head["events"][cursor-1]["hash"] if cursor else None
        if payload.get("identity_hash") != digest(self.identity):
            raise IntegrityError("Algorithm state belongs to a different unit identity")
        if payload.get("cursor") != cursor or payload.get("prefix_hash") != expected_prefix:
            raise IntegrityError("Algorithm state does not match the committed event prefix")
        if digest(payload.get("rng_state")) != digest(self.head.get("rng_state")):
            raise IntegrityError("Head and algorithm checkpoint disagree on RNG state")
        expected_reference = f"states/{cursor:06d}_{digest(payload)}.json.gz"
        if str(relative) != expected_reference:
            raise IntegrityError("Algorithm checkpoint filename/content identity differs")
        return payload

    def _verify_event_payload(self, payload, reference, index):
        if digest(payload) != reference["hash"] or payload.get("index") != index:
            raise IntegrityError("Event content differs from committed reference")
        if payload.get("identity_hash") != digest(self.identity):
            raise IntegrityError("Committed event belongs to a different unit")
        if payload.get("previous_hash") != reference["previous_hash"]:
            raise IntegrityError("Committed event references a conflicting history")

    def verify(self, deep=False):
        previous = None
        for i, item in enumerate(self.head["events"]):
            if item["index"] != i or item["previous_hash"] != previous:
                raise IntegrityError("Noncontiguous or conflicting event history")
            if deep:
                payload = load_envelope(self.root / item["path"])
                self._verify_event_payload(payload, item, i)
            previous = item["hash"]
        self._state_payload()
        return True

    def read(self, index):
        if index not in self._read_cache:
            ref = self.head["events"][index]
            payload = load_envelope(self.root / ref["path"])
            self._verify_event_payload(payload, ref, index)
            self._cache_event(index, payload["event"])
        self._read_cache.move_to_end(index)
        return self._read_cache[index]

    def _cache_event(self, index, event):
        self._read_cache[index] = event
        self._read_cache.move_to_end(index)
        while len(self._read_cache) > self._read_cache_limit:
            self._read_cache.popitem(last=False)

    def append(self, event):
        if self.readonly:
            raise PermissionError("Cannot append in analyze_only")
        i = len(self.head["events"])
        prev = self.head["events"][-1]["hash"] if i else None
        payload = {"identity_hash": digest(self.identity), "index": i, "previous_hash": prev, "event": event}
        content_hash = digest(payload)
        rel = f"events/{i:06d}_{content_hash}.json.gz"
        target = self.root / rel
        if target.exists():
            if digest(load_envelope(target)) != content_hash:
                raise IntegrityError("Immutable event collision")
        else:
            save_envelope(target, payload)
        # A durable immutable event always precedes the head referencing it.
        self.head["events"].append({"index": i, "hash": content_hash, "previous_hash": prev, "path": rel})
        self._save_head()
        self._cache_event(i, event)
        return i

    def checkpoint(self, state, cursor, rng_state, timing=None):
        if not isinstance(cursor, int) or isinstance(cursor, bool) or not 0 <= cursor <= len(self.head["events"]):
            raise IntegrityError("Checkpoint attempted before evidence commit")
        payload = {"identity_hash": digest(self.identity), "cursor": cursor,
                   "prefix_hash": self.head["events"][cursor-1]["hash"] if cursor else None,
                   "state": state, "rng_state": rng_state}
        rel = f"states/{cursor:06d}_{digest(payload)}.json.gz"
        save_envelope(self.root / rel, payload)
        self.head["algorithm_state"] = rel
        self.head["algorithm_cursor"] = cursor
        self.head["rng_state"] = rng_state
        if timing:
            self.head["timing_segments"].append(timing)
        self._save_head()

    def algorithm_state(self):
        payload = self._state_payload()
        return payload["state"] if payload is not None else None

    def begin_invocation(self, hardware):
        item = {"invocation_id": uuid.uuid4().hex, "started_at": time.time(),
                "hardware": hardware, "finished": False, "observed_seconds_lower_bound": 0.0}
        self.head["invocations"].append(item)
        self._save_head()
        return item["invocation_id"]

    def mark_elapsed(self, invocation_id, seconds, finished=False):
        for item in self.head["invocations"]:
            if item["invocation_id"] == invocation_id:
                item["observed_seconds_lower_bound"] = float(seconds)
                item["finished"] = bool(finished)
                item["finished_at"] = time.time() if finished else None
                self._save_head()
                return
        raise IntegrityError("Unknown invocation")

    def finish(self, summary):
        self.head["complete"] = bool(summary.get("complete", False))
        self.head["summary"] = summary
        self._save_head()


def verify_export(root):
    root = Path(root)
    try:
        head = load_envelope(root / "commit.json.gz")
    except Exception:
        head = load_envelope(root / "commit.previous.json.gz")
    store = UnitStore(root, head["identity"], readonly=True)
    store.verify(deep=True)
    return {"identity": store.head["identity"], "head_hash": digest(store.head),
            "events": len(store.head["events"]),
            "recovered_previous_head": bool(store.head.get("recovered_previous_head"))}


def merge_unit_exports(source_roots, destination):
    """Merge disjoint verified immutable unit exports; reject any differing history."""
    import shutil
    destination = Path(destination)
    report = []
    for root in map(Path, source_roots):
        checked = verify_export(root)
        unit_id = checked["identity"]["unit_id"]
        target = destination / unit_id
        if target.exists():
            existing = verify_export(target)
            if existing["head_hash"] != checked["head_hash"]:
                raise IntegrityError(f"Conflicting histories for {unit_id}; no automatic overwrite")
            report.append({"unit_id": unit_id, "status": "identical_duplicate"})
        else:
            shutil.copytree(root, target)
            verify_export(target)
            report.append({"unit_id": unit_id, "status": "imported"})
    return report
