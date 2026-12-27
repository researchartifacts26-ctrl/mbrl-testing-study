"""Read-only, resumable analysis of the pinned compact PETS evidence snapshot.

Only this program's new publication-completion directory is written. The source collector,
raw record ZIPs, model/environment code and original locks are never accessed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextvars
from dataclasses import dataclass
import datetime
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import socket
import stat
import tempfile
import time
import uuid
import zipfile


VERSION = "pets_publication_completion_v1"
DIAGNOSTIC = "PETS_Pendulum_Publication_Completion_v1"
HERE = Path(__file__).resolve().parent
SOURCE_ROOT = Path("/content/drive/MyDrive/mbrl-reporting-audits/PETS_Pendulum/verified_analysis_v1")
OUTPUT_ROOT = SOURCE_ROOT.parent / "publication_completion_v1"
SOURCE_OWNER = "9f7535eb90061a2b03313cbde7fff8fa304c812c5694d17191e1ec01020cd388"
SOURCE_PINS = {
    "OWNER.json": "72a12549d1ccc8dc096ed1b93cf1870a0d559f137466da7c56a09cc7a60022ce",
    "COVERAGE.json": "24635f43071e8b973d4361fdf2fa96e309bbe4d4f4c6c1642f6861683b17b355",
    "sessions/2d89456d9a4f47ee9c02ce6e272bab91/RESULT.json": "e1c693f3f93bdc72f23fb90e0b2b2c9af4491580bfb5e8997221250eb6693715",
}
SOURCE_COMMIT_DIGEST = "aa6de691e18c98cbcfd3bbc02799622681d7ba974d6b41239d54b9a07cf6a362"
MAX_JSON = 32 << 20
MAX_COMPRESSED = 128 << 20
MAX_EXPANDED_SEGMENT = 512 << 20
MAX_LINE = 256 << 10
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX32 = re.compile(r"^[0-9a-f]{32}$")
_WRITE_SCOPE = contextvars.ContextVar("publication_write_scope", default=None)


class AnalysisError(RuntimeError):
    pass


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return sha(canonical(value))


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AnalysisError("Duplicate JSON key")
        result[key] = value
    return result


def parse(raw):
    return json.loads(raw, object_pairs_hook=_pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(AnalysisError("Nonfinite JSON")))


def relative(value):
    if not isinstance(value, str) or "\\" in value:
        raise AnalysisError("Invalid relative path")
    p = PurePosixPath(value)
    if p.is_absolute() or not p.parts or any(x in ("", ".", "..") for x in p.parts) or str(p) != value:
        raise AnalysisError("Noncanonical relative path")
    return p


def absolute(value):
    p = Path(value)
    if not p.is_absolute() or ".." in p.parts or len(p.parts) < 3 or p.resolve(strict=False) != p:
        raise AnalysisError("Unsafe absolute path: " + str(p))
    return p


def inside(path, root):
    return path == root or root in path.parents


def joined(root, value):
    return absolute(root.joinpath(*relative(value).parts))


def read_stable(path, maximum=MAX_JSON):
    p = absolute(path)
    before = p.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode) or before.st_size > maximum:
        raise AnalysisError("Nonregular or oversized file: " + str(p))
    with p.open("rb") as stream:
        raw = stream.read(maximum + 1)
    after = p.stat(follow_symlinks=False)
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino) or len(raw) != before.st_size:
        raise AnalysisError("File changed during read: " + str(p))
    return raw


def local_save(path, value):
    path = absolute(path)
    if inside(path, Path("/content/drive")):
        raise AnalysisError("Supervisor report/progress must be local")
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("xb") as stream:
        stream.write(canonical(value) + b"\n")
    os.replace(temporary, path)


def code_fingerprint():
    return digest({name: sha((HERE / name).read_bytes()) for name in
                   ("publication_pipeline.py", "scientific_core.py", "distribution_core.py",
                    "publication_reports.py", "evidence_audit.py")})


@dataclass(frozen=True)
class Bindings:
    source_root: Path = SOURCE_ROOT
    output_root: Path = OUTPUT_ROOT
    pins: dict | None = None
    source_owner: str = SOURCE_OWNER
    commit_digest: str = SOURCE_COMMIT_DIGEST
    segments: int = 3234
    stores: int = 995
    events: int = 576277
    source_zip: Path | None = None  # Test/local-review API only; never a CLI option.
    zip_prefix: str = "verified_analysis_v1"

    def __post_init__(self):
        for key in ("source_root", "output_root"):
            object.__setattr__(self, key, Path(getattr(self, key)))
        object.__setattr__(self, "pins", dict(SOURCE_PINS if self.pins is None else self.pins))
        if self.source_zip is not None:
            object.__setattr__(self, "source_zip", Path(self.source_zip))


class Source:
    def __init__(self, bindings):
        self.root = absolute(bindings.source_root)
        self.zip = None
        self.prefix = relative(bindings.zip_prefix).as_posix() + "/"
        if bindings.source_zip is not None:
            self.zip = zipfile.ZipFile(absolute(bindings.source_zip))
            names = self.zip.namelist()
            if len(names) != len(set(names)) or len(names) > 100000:
                raise AnalysisError("Duplicate or excessive source ZIP entries")
            for item in self.zip.infolist():
                relative(item.filename.rstrip("/"))
                if not item.filename.startswith(self.prefix) or item.flag_bits & 1:
                    raise AnalysisError("Foreign/encrypted source ZIP entry")
            self.names = set(names)
        elif not self.root.is_dir():
            raise AnalysisError("Compact evidence source directory is missing")

    def close(self):
        if self.zip is not None:
            self.zip.close()

    def read(self, value, maximum=MAX_JSON):
        relative(value)
        if self.zip is None:
            return read_stable(joined(self.root, value), maximum)
        member = self.prefix + value
        info = self.zip.getinfo(member)
        if info.is_dir() or info.file_size > maximum:
            raise AnalysisError("Oversized/invalid source ZIP member")
        with self.zip.open(info) as stream:
            raw = stream.read(maximum + 1)
        if len(raw) != info.file_size:
            raise AnalysisError("Source ZIP member size mismatch")
        return raw

    def exists(self, value):
        relative(value)
        return (joined(self.root, value).exists() if self.zip is None
                else self.prefix + value in self.names)

    def commit_names(self):
        if self.zip is None:
            folder = joined(self.root, "commits")
            return sorted("commits/" + p.name for p in folder.iterdir() if ".tmp-" not in p.name)
        return sorted(n[len(self.prefix):] for n in self.names
                      if n.startswith(self.prefix + "commits/") and not n.endswith("/") and ".tmp-" not in n)


def _check_source_pins(source, bindings, emit):
    if source.exists("RUN_LOCK.json"):
        raise AnalysisError("The source verification pipeline still has a RUN_LOCK; do not overlap")
    values = {}
    for name, expected in bindings.pins.items():
        emit("Reading pinned compact control", relative_path=name)
        raw = source.read(name)
        if sha(raw) != expected:
            raise AnalysisError("Pinned compact control changed: " + name)
        values[name] = parse(raw)
    owner = values.get("OWNER.json", {})
    if owner.get("owner_fingerprint") != bindings.source_owner or digest(owner.get("identity")) != bindings.source_owner:
        raise AnalysisError("Compact source owner identity mismatch")
    result_names = [name for name in values if name.endswith("/RESULT.json")]
    if len(result_names) != 1:
        raise AnalysisError("Exactly one pinned successful source result is required")
    result = values[result_names[0]]
    if (result.get("status") != "COMPLETED_VERIFIED_SNAPSHOT_ANALYSIS_HELD"
            or result.get("own_analysis_lock_released") is not True
            or result.get("all_planned_segment_payloads_verified_at_least_once") is not True
            or result.get("complete_saved_receipt_chain_verified") is not True
            or result.get("checkpoint_totals_reconciled") is not True
            or result.get("segments_committed_total") != bindings.segments
            or result.get("verified_stores_finished") != bindings.stores
            or result.get("verified_events") != bindings.events):
        raise AnalysisError("Source result is not the required completed snapshot")
    return values


def _read_commit(source, name, sequence, bindings):
    raw = source.read(name)
    c = parse(raw)
    if (not isinstance(c, dict) or c.get("version") != "pets_verified_analysis_v1"
            or c.get("complete") is not True or c.get("sequence") != sequence
            or c.get("owner_fingerprint") != bindings.source_owner
            or c.get("self_sha256") != digest({k: v for k, v in c.items() if k != "self_sha256"})):
        raise AnalysisError("Invalid compact commit: " + name)
    v = c.get("verification", {})
    store = v.get("store_summary")
    if (v.get("full_segment_payload_verified") is not True or v.get("receipt_verified") is not True
            or not isinstance(store, dict) or not HEX64.fullmatch(str(store.get("store_id", "")))
            or not isinstance(c.get("files"), list) or not c["files"]):
        raise AnalysisError("Incomplete compact verification: " + name)
    seen = set()
    for item in c["files"]:
        p = item.get("relative_path")
        relative(p)
        if (not re.fullmatch(r"partitions/segment_%08d_[0-9a-f]{32}/[^/]+" % sequence, p)
                or p in seen or type(item.get("bytes")) is not int or not 0 <= item["bytes"] <= MAX_COMPRESSED
                or not HEX64.fullmatch(str(item.get("sha256", "")))):
            raise AnalysisError("Invalid compact projection reference")
        seen.add(p)
    return raw, c


def _inventory(source, bindings, emit):
    expected = ["commits/segment_%08d.json" % i for i in range(bindings.segments)]
    emit("Enumerating compact verification receipts")
    if source.commit_names() != expected:
        raise AnalysisError("Missing or unexpected compact commit inventory")
    ordered_hashes, groups = [], []
    seen_ids = set()
    records = 0
    record_types = Counter()
    for sequence, name in enumerate(expected):
        emit("Reading compact verification receipt", sequence=sequence, total=bindings.segments)
        raw, c = _read_commit(source, name, sequence, bindings)
        ordered_hashes.append((name, sha(raw)))
        s = c["verification"]["store_summary"]
        if not groups or s["store_id"] != groups[-1]["store"]["store_id"]:
            if s["store_id"] in seen_ids:
                raise AnalysisError("A compact store appears in disjoint segments")
            seen_ids.add(s["store_id"])
            groups.append({"store": s, "commits": []})
        if groups[-1]["store"] != s:
            raise AnalysisError("Store identity changed across compact segments")
        groups[-1]["commits"].append({"name": name, "sha256": sha(raw), "body": c})
        stats = c["verification"]["stats"]
        count = stats.get("projected_events")
        if type(count) is not int or count < 0:
            raise AnalysisError("Invalid compact event count")
        records += count
        record_types.update(stats.get("record_type_counts", {}))
    if digest(ordered_hashes) != bindings.commit_digest or len(groups) != bindings.stores or records != bindings.events:
        raise AnalysisError("Compact commit identity/inventory totals differ from the pinned upload")
    for group in groups:
        group["source_store_digest"] = digest([(v["name"], v["sha256"]) for v in group["commits"]])
        if sum(c["body"]["verification"]["stats"]["projected_events"] for c in group["commits"]) != group["store"].get("events_total"):
            raise AnalysisError("Store event total disagrees with its compact receipts")
    emit("Pinned compact receipt inventory verified", stores=len(groups), events=records)
    return groups, dict(record_types)


def _wrappers(source, group, emit, state):
    store = group["store"]
    event_index, last_chunk = 0, -1
    chunk_hash = None
    for pinned in group["commits"]:
        raw_commit = source.read(pinned["name"])
        if sha(raw_commit) != pinned["sha256"]:
            raise AnalysisError("Source compact commit changed before reading payload")
        commit = pinned["body"]
        segment_count, types = 0, Counter()
        for item in commit["files"]:
            emit("Reading checksummed compact records", sequence=commit["sequence"], store_id=store["store_id"])
            raw = source.read(item["relative_path"], MAX_COMPRESSED)
            if len(raw) != item["bytes"] or sha(raw) != item["sha256"]:
                raise AnalysisError("Compact projection checksum/size mismatch")
            expanded = 0
            with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as stream:
                while True:
                    line = stream.readline(MAX_LINE + 1)
                    if not line:
                        break
                    expanded += len(line)
                    if len(line) > MAX_LINE or expanded > MAX_EXPANDED_SEGMENT or not line.endswith(b"\n"):
                        raise AnalysisError("Invalid/oversized compact record framing")
                    wrapper = parse(line)
                    p = wrapper.get("provenance", {})
                    record = wrapper.get("record")
                    chunk = p.get("chunk_index")
                    raw_hash = p.get("raw_chunk_sha256")
                    if (wrapper.get("projection_version") != "pets_ordered_projection_v1"
                            or p.get("store_id") != store["store_id"] or p.get("segment_sequence") != commit["sequence"]
                            or type(p.get("event_index")) is not int or p["event_index"] != event_index
                            or type(chunk) is not int or chunk < 0 or chunk not in (last_chunk, last_chunk + 1)
                            or not isinstance(raw_hash, str) or not HEX64.fullmatch(raw_hash)
                            or not isinstance(record, dict)):
                        raise AnalysisError("Compact record provenance/order/schema mismatch")
                    if chunk == last_chunk and chunk_hash != raw_hash:
                        raise AnalysisError("Compact records disagree on raw chunk identity")
                    if chunk != last_chunk:
                        last_chunk, chunk_hash = chunk, raw_hash
                    segment_count += 1
                    event_index += 1
                    types[str(record.get("record_type", "<missing>"))] += 1
                    if event_index % 1000 == 0:
                        emit("Compact record validation advanced", store_id=store["store_id"], records=event_index)
                    yield wrapper
        expected = commit["verification"]["stats"]
        if segment_count != expected["projected_events"] or dict(types) != expected["record_type_counts"]:
            raise AnalysisError("Compact payload counts differ from verified receipt")
    if event_index != store["events_total"] or last_chunk + 1 != store["chunks_total"]:
        raise AnalysisError("Compact store count/chunk coverage incomplete")
    state.update(fully_consumed=True, events=event_index)


def default_config():
    return {"run_id": uuid.uuid4().hex, "code_fingerprint": code_fingerprint(),
            "confirm_no_other_analysis_writers": False, "confirm_previous_analysis_stopped": False,
            "expected_analysis_lock_token": None, "max_session_seconds": 6 * 3600,
            "max_stores_this_session": None, "max_derived_output_bytes": 4 << 30}


def _config(value):
    allowed = set(default_config())
    if not isinstance(value, dict) or set(value) - allowed:
        raise AnalysisError("Unknown publication configuration")
    out = default_config()
    out.update(value)
    if out["confirm_no_other_analysis_writers"] is not True or out["code_fingerprint"] != code_fingerprint():
        raise AnalysisError("Explicit idle-analysis confirmation and exact code fingerprint are required")
    if not isinstance(out["run_id"], str) or not HEX32.fullmatch(out["run_id"]):
        raise AnalysisError("Invalid run ID")
    duration = out["max_session_seconds"]
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or not 0 < duration <= 20 * 3600:
        raise AnalysisError("Session budget must be finite, positive, at most20hours")
    if type(out["max_derived_output_bytes"]) is not int or not 1 <= out["max_derived_output_bytes"] <= 16 << 30:
        raise AnalysisError("Invalid derived-output budget")
    if out["max_stores_this_session"] is not None and (type(out["max_stores_this_session"]) is not int or out["max_stores_this_session"] < 1):
        raise AnalysisError("Invalid store-count budget")
    if type(out["confirm_previous_analysis_stopped"]) is not bool:
        raise AnalysisError("Stopped-analysis confirmation must be Boolean")
    return out


def _usage(root, emit):
    total, count = 0, 0
    for directory, folders, files in os.walk(root, followlinks=False):
        for name in folders + files:
            p = Path(directory) / name
            if p.is_symlink():
                raise AnalysisError("Derived output contains a symlink")
        for name in files:
            p = Path(directory) / name
            s = p.stat(follow_symlinks=False)
            if not stat.S_ISREG(s.st_mode):
                raise AnalysisError("Derived output contains a nonregular file")
            total += s.st_size
            count += 1
            if count > 30000:
                raise AnalysisError("Derived output file-count bound exceeded")
            if count % 100 == 0:
                emit("Accounting saved publication output", files=count)
    return total


def _write(path, raw):
    path = absolute(path)
    scope = _WRITE_SCOPE.get()
    if scope is None or not inside(path, scope["root"]):
        raise AnalysisError("Write outside owned publication root")
    if scope["used"] + len(raw) > scope["limit"]:
        raise AnalysisError("Derived-output storage budget reached; no original evidence was changed")
    scope["used"] += len(raw)
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    if read_stable(path, max(MAX_JSON, len(raw))) != raw:
        raise AnalysisError("New output did not read back identically")


def _publish(path, raw):
    if path.exists():
        raise AnalysisError("Refusing to overwrite an immutable publication receipt")
    temp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    _write(temp, raw)
    if path.exists():
        raise AnalysisError("Output receipt appeared while publishing")
    os.replace(temp, path)
    if read_stable(path) != raw:
        raise AnalysisError("Published receipt readback mismatch")


def _setup(bindings, config, emit):
    root = absolute(bindings.output_root)
    source_root = absolute(bindings.source_root)
    if inside(root, source_root) or inside(source_root, root):
        raise AnalysisError("Source and new publication output overlap")
    if root.parent.resolve(strict=True) != root.parent:
        raise AnalysisError("Unsafe publication parent directory")
    identity = {"version": VERSION, "source_root": str(source_root), "source_owner": bindings.source_owner,
                "source_pins": bindings.pins, "source_commit_digest": bindings.commit_digest,
                "code_fingerprint": config["code_fingerprint"], "experiments_run": False}
    fingerprint = digest(identity)
    if root.exists():
        owner_path = root / "OWNER.json"
        if not root.is_dir() or not owner_path.is_file():
            raise AnalysisError("Existing publication folder has no matching owner")
        owner = parse(read_stable(owner_path))
        if owner.get("identity") != identity or owner.get("owner_fingerprint") != fingerprint:
            raise AnalysisError("Existing publication output belongs to different code/source")
        _WRITE_SCOPE.get()["used"] = _usage(root, emit)
    else:
        root.mkdir()
        _write(root / "OWNER.json", canonical({"identity": identity, "owner_fingerprint": fingerprint, "created_at_utc": now()}) + b"\n")
    for name in ("stores", "commits", "sessions", "reports", "lock_history"):
        p = joined(root, name)
        p.mkdir(exist_ok=True)
        if not p.is_dir():
            raise AnalysisError("Invalid publication subdirectory")
    lock = root / "RUN_LOCK.json"
    if lock.exists():
        oldraw = read_stable(lock, 1 << 20)
        old = parse(oldraw)
        token = old.get("analysis_invocation_id")
        if (config["confirm_previous_analysis_stopped"] is not True
                or not isinstance(token, str) or not HEX32.fullmatch(token)
                or config["expected_analysis_lock_token"] != token
                or old.get("owner_fingerprint") != fingerprint):
            raise AnalysisError("Previous publication analysis lock remains; after confirming its runtime stopped, supply exact token: " + str(token))
        if old.get("host") == socket.gethostname() and type(old.get("pid")) is int:
            try:
                os.kill(old["pid"], 0)
            except ProcessLookupError:
                pass
            else:
                raise AnalysisError("Previous publication analysis PID is still present on this host")
        _write(root / "lock_history" / (token + "_" + uuid.uuid4().hex + ".json"),
               canonical({"explicitly_confirmed_stopped": True, "old_lock": old, "old_lock_sha256": sha(oldraw), "at_utc": now()}) + b"\n")
        if read_stable(lock) != oldraw:
            raise AnalysisError("Previous publication analysis lock changed before audited release")
        lock.unlink()
        _WRITE_SCOPE.get()["used"] -= len(oldraw)
    token = uuid.uuid4().hex
    raw = canonical({"version": VERSION, "owner_fingerprint": fingerprint,
                     "analysis_invocation_id": token, "run_id": config["run_id"],
                     "host": socket.gethostname(), "pid": os.getpid(), "created_at_utc": now()}) + b"\n"
    _write(lock, raw)
    return fingerprint, token, raw


def run(config, report_path, progress_path, *, bindings=None, summarize_function=None, reports_function=None):
    bindings = Bindings() if bindings is None else bindings
    run_id = config.get("run_id", uuid.uuid4().hex) if isinstance(config, dict) else uuid.uuid4().hex
    started, last_save = time.monotonic(), 0.0
    source = None
    lock_raw = fingerprint = session = None
    scope_token = None
    local_safe = False
    event_index = 0
    report = {"diagnostic": DIAGNOSTIC, "version": VERSION, "run_id": run_id, "status": "RUNNING",
              "started_at_utc": now(), "source_root": str(bindings.source_root), "output_root": str(bindings.output_root),
              "original_evidence_read_only": True, "experiments_run": False, "collection_started": False,
              "original_locks_released": 0, "publication_metrics_computed": False, "scientific_validity_finalized": False,
              "publication_finalized": False, "full_raw_trace_verified": False,
              "available_publication_analyses_computed": False,
              "all_required_publication_analyses_completed": False,
              "publication_completion_scope": "Available analyses of the pinned saved-record projection only; unresolved evidence, design and validity requirements remain explicit gaps.",
              "snapshot_is_atomic": False,
              "automatic_retry": False, "stores_committed_total": 0, "stores_analyzed_this_session": 0,
              "stores_reused": 0, "all_compact_payloads_rehashed_this_session": False,
              "verification_scope": "Pinned compact projection snapshot only. Resumed store summaries are historical analysis with exact current source-commit identity; original raw archives, trace/native assets and collector locks are not accessed."}

    def emit(stage, **details):
        nonlocal event_index, last_save
        event_index += 1
        event = {"run_id": run_id, "event_index": event_index, "stage": stage, "details": details,
                 "elapsed_seconds": round(time.monotonic() - started, 3)}
        report["last_progress"] = event
        if local_safe and (time.monotonic() - last_save >= 0.4 or "committed" in stage.lower()):
            local_save(progress_path, event)
            local_save(report_path, report)
            last_save = time.monotonic()

    def summary_save(final=False):
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        if _WRITE_SCOPE.get() is not None:
            report["derived_storage_bytes_observed_or_written"] = _WRITE_SCOPE.get()["used"]
        local_save(report_path, report)
        if fingerprint is None:
            return
        body = dict(report, owner_fingerprint=fingerprint)
        if final:
            body.update(status="FINALIZATION_PENDING", analysis_stage_status=report["status"],
                        final_session_result_path=str(session / "RESULT.json"))
        path = bindings.output_root / ("FINAL_REPORT.json" if final else "PROGRESS.json")
        oldsize = 0
        if path.exists():
            oldraw = read_stable(path)
            if parse(oldraw).get("owner_fingerprint") != fingerprint:
                raise AnalysisError("Publication progress/report has foreign ownership")
            oldsize = len(oldraw)
        raw = canonical(body) + b"\n"
        temp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
        _write(temp, raw)
        os.replace(temp, path)
        _WRITE_SCOPE.get()["used"] -= oldsize
        if read_stable(path) != raw:
            raise AnalysisError("Publication progress readback mismatch")

    try:
        for path in (report_path, progress_path):
            p = absolute(path)
            if inside(p, bindings.source_root) or inside(p, bindings.output_root) or inside(p, Path("/content/drive")):
                raise AnalysisError("Local supervisor reports must stay outside all source/output roots")
        if Path(report_path) == Path(progress_path):
            raise AnalysisError("Local report and progress must differ")
        local_safe = True
        config = _config(config)
        source = Source(bindings)
        controls = _check_source_pins(source, bindings, emit)
        groups, expected_types = _inventory(source, bindings, emit)
        report.update(planned_stores=bindings.stores, planned_segments=bindings.segments,
                      planned_events=bindings.events, source_commit_inventory_verified=True)
        scope_token = _WRITE_SCOPE.set({"root": absolute(bindings.output_root), "used": 0,
                                       "limit": config["max_derived_output_bytes"]})
        fingerprint, token, lock_raw = _setup(bindings, config, emit)
        report.update(owner_fingerprint=fingerprint, analysis_invocation_id=token)
        session = bindings.output_root / "sessions" / run_id
        session.mkdir()
        _write(session / "CONFIG.json", canonical(config) + b"\n")
        if summarize_function is None:
            from distribution_core import summarize_store
            summarize_function = summarize_store
        if reports_function is None:
            from publication_reports import generate_reports
            reports_function = generate_reports
        summaries = []
        source_events = 0
        stop = None
        for index, group in enumerate(groups):
            if time.monotonic() - started >= config["max_session_seconds"]:
                stop = "PAUSED_SESSION_BUDGET"
                break
            if source.exists("RUN_LOCK.json"):
                raise AnalysisError("A source verification writer appeared; no overlapping analysis")
            if read_stable(bindings.output_root / "RUN_LOCK.json") != lock_raw:
                raise AnalysisError("Own publication analysis lock changed; no further writes authorized")
            if index % 50 == 0:
                _check_source_pins(source, bindings, emit)
            store = group["store"]
            sid = store["store_id"]
            marker_path = bindings.output_root / "commits" / (sid + ".json")
            if marker_path.exists():
                marker = parse(read_stable(marker_path))
                if (marker.get("self_sha256") != digest({k: v for k, v in marker.items() if k != "self_sha256"})
                        or marker.get("owner_fingerprint") != fingerprint or marker.get("store_id") != sid
                        or marker.get("source_store_digest") != group["source_store_digest"]
                        or marker.get("complete") is not True):
                    raise AnalysisError("Invalid historical store analysis receipt")
                item = marker["summary_file"]
                p = joined(bindings.output_root, item["relative_path"])
                if not inside(p, bindings.output_root / "stores"):
                    raise AnalysisError("Historical summary is outside owned stores")
                raw = read_stable(p)
                if sha(raw) != item["sha256"] or len(raw) != item["bytes"]:
                    raise AnalysisError("Historical store summary checksum mismatch")
                value = parse(raw)
                report["stores_reused"] += 1
            else:
                limit = config["max_stores_this_session"]
                if limit is not None and report["stores_analyzed_this_session"] >= limit:
                    stop = "PAUSED_STORE_LIMIT"
                    break
                iterator_state = {"fully_consumed": False}
                value = summarize_function(store, _wrappers(source, group, emit, iterator_state), emit=emit)
                if not iterator_state["fully_consumed"] or not isinstance(value, dict):
                    raise AnalysisError("Scientific summarizer did not consume the complete checked store")
                raw = canonical(value) + b"\n"
                if len(raw) > MAX_JSON:
                    raise AnalysisError("Scientific store summary exceeds limit")
                if _WRITE_SCOPE.get()["used"] + len(raw) + (16 << 20) > config["max_derived_output_bytes"]:
                    stop = "PAUSED_DERIVED_STORAGE_BUDGET"
                    break
                for c in group["commits"]:
                    if sha(source.read(c["name"])) != c["sha256"]:
                        raise AnalysisError("Source compact receipt changed during analysis")
                file_path = bindings.output_root / "stores" / (sid + "_" + uuid.uuid4().hex + ".json")
                if read_stable(bindings.output_root / "RUN_LOCK.json") != lock_raw:
                    raise AnalysisError("Own publication analysis lock changed before store commit")
                _write(file_path, raw)
                marker = {"version": VERSION, "owner_fingerprint": fingerprint, "store_id": sid,
                          "source_store_digest": group["source_store_digest"], "complete": True,
                          "source_events": store["events_total"], "analyzed_at_utc": now(),
                          "summary_file": {"relative_path": str(file_path.relative_to(bindings.output_root)),
                                           "sha256": sha(raw), "bytes": len(raw)}}
                marker["self_sha256"] = digest(marker)
                _publish(marker_path, canonical(marker) + b"\n")
                report["stores_analyzed_this_session"] += 1
            summaries.append(value)
            source_events += store["events_total"]
            report.update(stores_committed_total=index + 1, source_events_accounted=source_events)
            emit("Publication store summary committed or safely reused", completed=index + 1, total=len(groups), store_id=sid)
            summary_save()
        if stop:
            report["status"] = stop
        else:
            if source_events != bindings.events or len(summaries) != bindings.stores:
                raise AnalysisError("Final compact analysis coverage mismatch")
            emit("Building available publication analyses and remaining-gap package", stores=len(summaries))
            if read_stable(bindings.output_root / "RUN_LOCK.json") != lock_raw:
                raise AnalysisError("Own publication analysis lock changed before reporting")
            with tempfile.TemporaryDirectory(prefix="pets_publication_reports_") as local:
                local_root = Path(local)
                outputs = reports_function(summaries, local_root, emit=emit)
                if not isinstance(outputs, dict) or not isinstance(outputs.get("files"), list) or not outputs["files"]:
                    raise AnalysisError("Publication reporting produced no auditable output files")
                directory = bindings.output_root / "reports" / run_id
                directory.mkdir()
                saved, names = [], set()
                for item in outputs["files"]:
                    p = absolute(item["path"] if isinstance(item, dict) else item)
                    if not inside(p, local_root) or p == local_root:
                        raise AnalysisError("Report generator returned a path outside local spool")
                    rel = p.relative_to(local_root).as_posix()
                    if rel in names:
                        raise AnalysisError("Duplicate report artifact path")
                    names.add(rel)
                    raw = read_stable(p, 256 << 20)
                    target = joined(directory, rel)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    emit("Saving publication-review artifact with readback", relative_path=rel, bytes=len(raw))
                    _write(target, raw)
                    saved.append({"relative_path": str(target.relative_to(bindings.output_root)), "bytes": len(raw), "sha256": sha(raw)})
                _write(directory / "ARTIFACT_MANIFEST.json", canonical({"owner_fingerprint": fingerprint, "files": saved}) + b"\n")
                report["analysis_outputs"] = {"files": saved, "summary": outputs.get("summary", {})}
                output_summary = outputs.get("summary", {})
                if (not isinstance(output_summary, dict)
                        or not isinstance(output_summary.get("remaining_publication_gaps"), list)
                        or output_summary.get("available_publication_analyses_computed") is not True
                        or output_summary.get("all_required_publication_analyses_completed") is not False):
                    raise AnalysisError("Publication review outputs lack explicit available-analysis and remaining-gap scope")
                report["remaining_publication_gaps"] = output_summary["remaining_publication_gaps"]
                report["reports_directory"] = str(directory)
            _check_source_pins(source, bindings, emit)
            report.update(status="COMPLETED_AVAILABLE_PUBLICATION_ANALYSES_REVIEW_REQUIRED",
                          all_compact_payloads_verified_at_least_once=True,
                          all_compact_payloads_rehashed_this_session=report["stores_reused"] == 0,
                          complete_input_inventory_verified=True, expected_record_totals_reconciled=True,
                          comparison_tables_computed=True, publication_metrics_computed=False,
                          available_publication_analyses_computed=True,
                          all_required_publication_analyses_completed=False,
                          scientific_validity_finalized=False)
        report["finished_at_utc"] = now()
        summary_save(final=True)
    except Exception as exc:
        report.update(status="STOP_ANALYSIS_ERROR" if fingerprint else "STOP_PREFLIGHT_ERROR",
                      error={"type": type(exc).__name__, "message": str(exc), "errno": getattr(exc, "errno", None)},
                      finished_at_utc=now())
        if local_safe:
            try:
                summary_save(final=fingerprint is not None and session is not None)
            except Exception as saving:
                report["drive_save_error"] = {"type": type(saving).__name__, "message": str(saving)}
    finally:
        if source is not None:
            source.close()
        if lock_raw is not None:
            try:
                lock_path = bindings.output_root / "RUN_LOCK.json"
                if read_stable(lock_path) != lock_raw:
                    raise AnalysisError("Own publication analysis lock changed; left untouched")
                lock_path.unlink()
                _WRITE_SCOPE.get()["used"] -= len(lock_raw)
                report["own_analysis_lock_released"] = True
            except Exception as exc:
                report.update(status="STOP_ANALYSIS_LOCK_RELEASE_UNCONFIRMED", own_analysis_lock_released=False,
                              lock_release_error={"type": type(exc).__name__, "message": str(exc)})
        report.update(elapsed_seconds=round(time.monotonic() - started, 3), finished_at_utc=now())
        if session is not None:
            try:
                report["drive_report_path"] = str(session / "RESULT.json")
                report["drive_report_save_status"] = "SAVED_AND_READ_BACK"
                _write(session / "RESULT.json", canonical(report) + b"\n")
            except Exception as exc:
                report.update(status="STOP_FINAL_REPORT_SAVE_UNCONFIRMED", drive_report_save_status="UNCONFIRMED",
                              final_report_save_error={"type": type(exc).__name__, "message": str(exc)})
        if local_safe:
            local_save(report_path, report)
        if scope_token is not None:
            _WRITE_SCOPE.reset(scope_token)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--progress", required=True)
    args = parser.parse_args()
    p = absolute(args.config)
    if inside(p, Path("/content/drive")):
        raise AnalysisError("Run configuration must be runtime-local")
    report = run(parse(read_stable(p, 1 << 20)), args.report, args.progress)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 2 if report["status"].startswith("STOP_") else 0


if __name__ == "__main__":
    raise SystemExit(main())

