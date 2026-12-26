"""Read-only, resumable saved-record audit; no agent/environment imports.

The pinned review is used only to recover the already audited reference index
and its denominators. The canonical index and inventory must match prior audit
digests exactly. No input-overlap analysis is performed by this program.
"""
from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import io
import json
import os
import queue
import re
import threading
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath

from cartpole_matched_io import BoundedIO, IOFailure, strict_json, load_json_file
from cartpole_matched_verify import canonical, digest, verify_case, FRAMEWORKS, FAULTS
from cartpole_matched_report import summarize

VERSION = "1.0.0"
MIB = 1024 ** 2
REVIEW_SHA256 = "38656fd8977263eff07fc19a3b8aad00233eb52dd41936e50c6404c246f5b2ff"
REVIEW_BYTES = 189813806
INDEX_SHA256 = "db65e4689f5620a4f43d2c44f5b6351d4ac7304571a5a2e0f749f41226cf0384"
INVENTORY_SHA256 = "3de6e882df47d2c46e7cd085cf0ab169575fba9de3c80f579cfd2c1f199978ca"
SOURCE_ROOT = "/content/drive/MyDrive/mbrl-testing-revision/muzero_cartpole/muzero_cartpole_neural_reuse_v3"
REVIEW_ZIP = "/content/drive/MyDrive/mbrl-testing-revision/analysis_publication/Cartpole_Muzero/CartPole_DLBT_Repack_v3/review_exports/Cartpole_Muzero_Review_v3_20261221T133652Z_c363ecd6.zip"
OUTPUT_ROOT = "/content/drive/MyDrive/mbrl-testing-revision/analysis_publication/Cartpole_Muzero/CartPole_Matched_Verification_v1"
PREPARED_PATH = "inputs/target_references_" + INDEX_SHA256 + ".json.gz"
ORDER = {k: i for i, k in enumerate(("QD-Testing", "MDPFuzz", "GMBT", "CureFuzz"))}
HEX = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9]{7}_[0-9a-f]{10}\.json$")
RUN_FIELDS = ("framework", "controller", "condition", "tester_rep")
TRANSIENT = {"unresolved_io_timeout", "unresolved_io_time_budget", "unresolved_io_os_error", "unresolved_io_worker_exited"}


class AuditConflict(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise AuditConflict(message)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(MIB), b""):
            h.update(block)
    return h.hexdigest()


def stamp():
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def write_json(path, value):
    Path(path).write_bytes(canonical(value) + b"\n")


def write_gz(path, value):
    with Path(path).open("wb") as out:
        with gzip.GzipFile(fileobj=out, mode="wb", mtime=0, filename="") as f:
            f.write(canonical(value))


def read_gz(path, limit=256 * MIB):
    with gzip.open(path, "rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise IOFailure("too_large", "Decompressed JSON exceeds explicit limit")
    return strict_json(raw)


def member_bytes(archive, name, limit):
    infos = [x for x in archive.infolist() if x.filename == name]
    require(len(infos) == 1, "Missing/duplicate archive member: " + name)
    require(0 <= infos[0].file_size <= limit, "Archive member exceeds limit: " + name)
    with archive.open(infos[0]) as f:
        raw = f.read(limit + 1)
    require(len(raw) <= limit, "Archive member decompression limit exceeded")
    return raw


def index_key(row):
    return row["source_store"], int(row["source_record_ordinal"])


def run_key(row):
    return tuple(row[k] for k in RUN_FIELDS)


def check_bundle(bundle, expected_index=INDEX_SHA256, expected_inventory=INVENTORY_SHA256,
                 expected_cases=58595, expected_runs=160):
    require(bundle.get("schema") == "cartpole_matched_reference_bundle_v1", "Wrong prepared-index schema")
    rows, inventory = bundle["index"], bundle["run_inventory"]
    require(len(rows) == expected_cases and len(inventory) == expected_runs, "Reference/inventory count mismatch")
    require(len({index_key(r) for r in rows}) == len(rows), "Duplicate candidate row in reference index")
    require(len({run_key(r) for r in inventory}) == len(inventory), "Duplicate inventory run")
    require(rows == sorted(rows, key=index_key), "Reference index order mismatch")
    require(inventory == sorted(inventory, key=run_key), "Inventory order mismatch")
    h = hashlib.sha256()
    for r in rows:
        h.update(canonical(r) + b"\n")
    require(h.hexdigest() == expected_index, "Reference index differs from existing verified missing-reference index")
    require(digest(inventory) == expected_inventory, "Denominators differ from existing publication audit")
    counts = collections.Counter(run_key(r) for r in rows)
    for r in inventory:
        require(counts[run_key(r)] == r["observed_injected_failures"], "Failure/reference coverage conflict")
    return bundle


def _review_eligible(r):
    p = r.get("physical_failure")
    t = r.get("trace", {}).get("state_summary", {})
    return (r.get("charged_physical_executions") == 1
            and r.get("common_endpoint_eligible") is True
            and r.get("_reporting_reduction", {}).get("common_endpoint_reaudit_eligible") is True
            and type(p) is bool and r.get("independent_truth", {}).get("failure") is p
            and t.get("physical_failure") is p
            and t.get("status") == "verified_from_stored_physical_states"
            and t.get("invalid_state_count") == 0 and r.get("process_error") is None
            and r.get("invalid_action") is not True
            and (p or r.get("success") is True))


def prepare_from_review(path, progress=print):
    """Rehydrate the SAME pinned reference index, never recalculate overlap."""
    require(Path(path).stat().st_size == REVIEW_BYTES and file_sha(path) == REVIEW_SHA256,
            "Pinned review ZIP byte count/SHA mismatch; no alternative campaign selected")
    rows, inventory = [], []
    with zipfile.ZipFile(path) as outer:
        summary = strict_json(member_bytes(outer, "EXPORT_SUMMARY.json", 8 * MIB))
        require(summary["successful_stores"] == 754, "Unexpected review coverage")
        selected = 0
        for unit in summary["successful_units"]:
            if (unit.get("role") != "tester_job"
                    or str(unit.get("label", "")).split("/")[0] not in FRAMEWORKS):
                continue
            # The frozen unit metadata, not filename guessing, selects the cohort.
            name = "review_units/" + unit["review_file"]
            raw = member_bytes(outer, name, 64 * MIB)
            require(len(raw) == unit["review_bytes"] and hashlib.sha256(raw).hexdigest() == unit["review_sha256"],
                    "Review-unit byte count/SHA mismatch")
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                mraw = member_bytes(z, "review_metadata.json.gz", 8 * MIB)
                with gzip.GzipFile(fileobj=io.BytesIO(mraw)) as stream:
                    mbytes = stream.read(32 * MIB + 1)
                require(len(mbytes) <= 32 * MIB, "Metadata decompression bound")
                meta = strict_json(mbytes)
                ident = meta["identity"]
                if (ident.get("framework") not in FRAMEWORKS or ident.get("condition") not in FAULTS
                        or ident.get("controller") != "declared_mcts25"):
                    continue
                require(unit["relative_store"] == "jobs/" + digest(ident), "Review-store identity mismatch")
                n = failures = 0
                raw_records = member_bytes(z, "review_records.jsonl.gz", 32 * MIB)
                total = 0
                with gzip.GzipFile(fileobj=io.BytesIO(raw_records)) as stream:
                    while True:
                        line = stream.readline(4 * MIB + 1)
                        if not line:
                            break
                        total += len(line)
                        require(len(line) <= 4 * MIB and total <= 128 * MIB, "Review record decompression bound")
                        r = strict_json(line)
                        if not _review_eligible(r):
                            continue
                        n += 1
                        if not r["physical_failure"]:
                            continue
                        failures += 1
                        c, red = r["counterfactual_confirmation"], r["_reporting_reduction"]
                        rows.append({**{k: ident[k] for k in RUN_FIELDS},
                                     "source_store": unit["relative_store"],
                                     "frozen_commit_file": meta["frozen_head"]["commit_file"],
                                     "frozen_commit_sha256": meta["frozen_head"]["sha256"],
                                     "review_unit_file": unit["review_file"],
                                     "source_record_ordinal": red["source_record_ordinal"],
                                     "source_record_canonical_sha256": red["source_record_canonical_sha256"],
                                     "faulty_episode_id": r["episode_id"], "input_id": r["input_id"],
                                     "clean_artifact_id": c["clean_artifact_id"],
                                     "clean_manifest_relative_path": c["manifest_path"],
                                     "clean_evidence_relative_path": c["evidence_path"],
                                     "clean_episode_id": c["clean_episode_id"],
                                     "annotation_status": c["status"],
                                     "in_common_framework_eligible_cohort": True})
                inventory.append({**{k: ident[k] for k in RUN_FIELDS},
                                  "eligible_injected_tests": n, "observed_injected_failures": failures})
                selected += 1
                if selected % 20 == 0:
                    progress(f"Recovered existing reference index: {selected}/160 runs; no execution or overlap analysis.", flush=True)
    bundle = {"schema": "cartpole_matched_reference_bundle_v1", "review_sha256": REVIEW_SHA256,
              "index": sorted(rows, key=index_key), "run_inventory": sorted(inventory, key=run_key)}
    return check_bundle(bundle)


def published_read(client, rel, limit=64 * MIB, deadline=None):
    completion, _ = client.read_json(rel + ".complete.json", scope="output", max_bytes=MIB, deadline=deadline)
    require(completion.get("output_relative_path") == rel and completion.get("verified_readback") is True,
            "Invalid publication completion receipt: " + rel)
    receipt = client.stage_output(rel, expected_sha256=completion["sha256"],
                                  expected_size=completion["bytes"], max_bytes=limit, deadline=deadline)
    return receipt


def prepare(config, local, outio):
    cached = local / "reference_bundle.json.gz"
    if cached.is_file():
        return check_bundle(read_gz(cached))
    try:
        staged = published_read(outio, PREPARED_PATH)
        return check_bundle(read_gz(staged["local_path"]))
    except IOFailure as exc:
        if exc.kind != "missing":
            raise
    print("Preparing the existing missing-reference index once from the pinned saved review ZIP.", flush=True)
    review = PurePosixPath(config.get("review_zip", REVIEW_ZIP))
    with BoundedIO(str(review.parent), local / "review_cache", timeout_seconds=300) as reader:
        staged = reader.stage(review.name, expected_sha256=REVIEW_SHA256,
                              expected_size=REVIEW_BYTES, max_bytes=256 * MIB)
    bundle = prepare_from_review(staged["local_path"])
    write_gz(cached, bundle)
    outio.publish(cached, PREPARED_PATH, max_bytes=64 * MIB)
    return bundle


def code_hashes():
    root = Path(__file__).resolve().parent
    names = ("cartpole_matched_audit.py", "cartpole_matched_io.py", "cartpole_matched_verify.py", "cartpole_matched_report.py")
    return {n: file_sha(root / n) for n in names}


class SessionBudget:
    def __init__(self, end, compressed_limit):
        self.end, self.limit, self.bytes = end, compressed_limit, 0
        self.lock = threading.Lock()

    def check(self):
        with self.lock:
            if time.monotonic() >= self.end:
                raise IOFailure("time_budget", "Bounded audit session reached its save reserve")
            if self.bytes >= self.limit:
                raise IOFailure("time_budget", "Session compressed-read budget reached")

    def add(self, receipt):
        with self.lock:
            if not receipt.get("cache_hit"):
                self.bytes += receipt["bytes"]


class Reader:
    def __init__(self, io_client, budget):
        self.client, self.budget = io_client, budget

    def stage(self, path, **kwargs):
        self.budget.check()
        rec = self.client.stage(path, deadline=self.budget.end, **kwargs)
        self.budget.add(rec)
        return rec

    def json(self, path, **kwargs):
        rec = self.stage(path, **kwargs)
        return load_json_file(rec["local_path"], max_bytes=kwargs.get("max_bytes", 16 * MIB)), rec


def frozen_chunks(first, reader):
    store = first["source_store"]
    require(re.fullmatch(r"jobs/[0-9a-f]{64}", store) is not None, "Invalid indexed source store")
    ident, irec = reader.json(store + "/identity.json", max_bytes=MIB)
    require(digest(ident) == store.split("/")[-1], "Original store identity differs from indexed job")
    require(all(ident[k] == first[k] for k in RUN_FIELDS), "Indexed run/store identity conflict")
    head = {"commit_file": first["frozen_commit_file"], "sha256": first["frozen_commit_sha256"]}
    chain, seen, previous_sequence = [], set(), None
    while head:
        require(isinstance(head, dict) and set(head) == {"commit_file", "sha256"}, "Invalid frozen parent schema")
        require(COMMIT.fullmatch(head["commit_file"]) and HEX.fullmatch(head["sha256"]), "Invalid frozen commit reference")
        require(head["sha256"] not in seen and len(seen) < 20000, "Cyclic/oversized commit history")
        seen.add(head["sha256"])
        m, mr = reader.json(store + "/commits/" + head["commit_file"],
                            expected_sha256=head["sha256"], max_bytes=8 * MIB)
        seq = m.get("sequence")
        require(type(seq) is int and seq >= 1 and (previous_sequence is None or seq == previous_sequence - 1),
                "Commit sequence is discontinuous")
        require(m.get("identity_hash") == digest(ident), "Commit identity mismatch")
        require(head["commit_file"].startswith(f"{seq:07d}_"), "Commit filename/sequence mismatch")
        require(type(m.get("row_count")) is int and m["row_count"] >= 0, "Invalid committed row count")
        files = m.get("files")
        require(isinstance(files, list) and all(isinstance(f, dict) for f in files), "Invalid committed files")
        require(len({f.get("path") for f in files}) == len(files), "Duplicate manifest paths")
        chunks = [f for f in files if str(f.get("path", "")).startswith("chunks/")]
        require(len(chunks) == 1, "Row-containing chunk not uniquely committed")
        f = chunks[0]
        require(re.fullmatch(r"chunks/[0-9]{7}_[0-9a-f]{10}\.json\.gz", f["path"]) is not None
                and HEX.fullmatch(str(f.get("sha256", ""))) and type(f.get("bytes")) is int and f["bytes"] >= 0,
                "Invalid chunk path/hash/size")
        chain.append({"file": f, "row_count": m["row_count"], "commit_sha256": mr["sha256"]})
        previous_sequence, head = seq, m.get("parent")
    require(previous_sequence == 1, "Frozen chain does not reach its initial commit")
    offset = 0
    for chunk in reversed(chain):
        chunk["start"] = offset
        offset += chunk["row_count"]
        chunk["end"] = offset
    return ident, list(reversed(chain)), irec


def failure_result(index, status, message, **extra):
    return {**{k: index[k] for k in RUN_FIELDS}, "source_store": index["source_store"],
            "source_record_ordinal": index["source_record_ordinal"],
            "source_record_canonical_sha256": index["source_record_canonical_sha256"],
            "faulty_episode_id": index["faulty_episode_id"], "clean_artifact_id": index["clean_artifact_id"],
            "status": status, "matched_verified": False, "classification": None,
            "reason_codes": [message], **extra}


def forget_local(receipt, owned_cache):
    """Discard only this tool's disposable local staged bytes; never Drive data."""
    if not receipt:
        return
    p, root = Path(receipt["local_path"]).resolve(), Path(owned_cache).resolve()
    require(p.is_relative_to(root) and p != root, "Refused cache deletion outside owned local cache")
    p.unlink(missing_ok=True)


def audit_store(cases, reader, cache_root, stop, emit):
    """Stream a source store once; retain only compact verification results."""
    ident, chunks, ident_receipt = frozen_chunks(cases[0], reader)
    lookup = {int(c["source_record_ordinal"]): c for c in cases}
    require(all(0 <= ordinal < chunks[-1]["end"] for ordinal in lookup), "Indexed ordinal outside frozen chain")
    for chunk in chunks:
        wanted = [i for i in lookup if chunk["start"] <= i < chunk["end"]]
        if not wanted:
            continue
        if stop.is_set():
            return
        f = chunk["file"]
        cr = reader.stage(cases[0]["source_store"] + "/" + f["path"], expected_sha256=f["sha256"],
                          expected_size=f["bytes"], max_bytes=128 * MIB)
        try:
            original = read_gz(cr["local_path"], 256 * MIB)
            require(isinstance(original, list) and len(original) == chunk["row_count"], "Committed chunk row-count mismatch")
            for ordinal in sorted(wanted):
                if stop.is_set():
                    return
                ref = lookup[ordinal]
                faulty = original[ordinal - chunk["start"]]
                require(digest(faulty) == ref["source_record_canonical_sha256"], "Frozen original row differs from index digest")
                aid = ref["clean_artifact_id"]
                require(HEX.fullmatch(aid) and ref["clean_manifest_relative_path"] == "assets/counterfactual_controls/" + aid + ".json"
                        and ref["clean_evidence_relative_path"] == "assets/counterfactual_controls/" + aid + ".json.gz",
                        "Unsafe indexed clean path")
                clean_receipt = manifest_receipt = None
                try:
                    manifest, manifest_receipt = reader.json(ref["clean_manifest_relative_path"], max_bytes=16 * MIB)
                    require(manifest.get("artifact_id") == aid and digest(manifest.get("identity")) == aid,
                            "Clean manifest immutable identity mismatch")
                    clean_receipt = reader.stage(ref["clean_evidence_relative_path"], expected_sha256=manifest["sha256"],
                                                 expected_size=manifest["bytes"], max_bytes=64 * MIB)
                    clean = read_gz(clean_receipt["local_path"], 128 * MIB)
                    result = verify_case(ref, faulty, manifest, clean, ident)
                    result.update(source_record_canonical_sha256=ref["source_record_canonical_sha256"],
                                  frozen_commit_file=ref["frozen_commit_file"], frozen_commit_sha256=ref["frozen_commit_sha256"],
                                  source_chunk_relative_path=f["path"], source_chunk_sha256=cr["sha256"],
                                  source_chunk_bytes=cr["bytes"], source_chunk_commit_sha256=chunk["commit_sha256"],
                                  source_identity_file_sha256=ident_receipt["sha256"],
                                  clean_manifest_relative_path=ref["clean_manifest_relative_path"],
                                  clean_manifest_sha256=manifest_receipt["sha256"],
                                  clean_evidence_relative_path=ref["clean_evidence_relative_path"],
                                  clean_evidence_sha256=clean_receipt["sha256"], clean_evidence_bytes=clean_receipt["bytes"])
                    emit(result)
                    if result.get("integrity_failure"):
                        raise AuditConflict("Scientific identity/integrity conflict: " + ", ".join(result["reason_codes"]))
                except IOFailure as exc:
                    emit(failure_result(ref, "unresolved_io_" + exc.kind, str(exc),
                                        required_clean_manifest=ref["clean_manifest_relative_path"],
                                        required_clean_evidence=ref["clean_evidence_relative_path"]))
                    if exc.kind not in {"missing", "too_large"}:
                        raise
                finally:
                    forget_local(clean_receipt, cache_root)
                    forget_local(manifest_receipt, cache_root)
        finally:
            forget_local(cr, cache_root)


def merge_result(results, value, references):
    key = index_key(value)
    require(key in references, "Checkpoint contains an unindexed case")
    ref = references[key]
    require(all(value.get(k) == ref[k] for k in RUN_FIELDS)
            and value.get("source_record_canonical_sha256") == ref["source_record_canonical_sha256"],
            "Checkpoint row is not bound to the pinned reference index")
    previous = results.get(key)
    if previous and previous["status"].startswith("verified_"):
        if not value["status"].startswith("verified_"):
            return  # A later/earlier unavailable attempt cannot erase a proof.
        require(canonical(previous) == canonical(value), "Conflicting verification results; stop without replacing evidence")
        return
    if previous and not value["status"].startswith("verified_"):
        # Keep the deterministic lexicographically earliest description for
        # unresolved duplicates. Never turn an unresolved state into a zero.
        if canonical(previous) < canonical(value):
            return
    results[key] = value


def restore(outio, checkpoint_dir, audit_id, references):
    results = {}
    listing = outio.list_outputs(checkpoint_dir, max_entries=10000)
    names = sorted(e["name"] for e in listing["entries"] if e["type"] == "file" and e["name"].endswith(".json.gz.complete.json"))
    for i, name in enumerate(names, 1):
        rel = checkpoint_dir + "/" + name.removesuffix(".complete.json")
        rec = published_read(outio, rel, limit=64 * MIB)
        segment = read_gz(rec["local_path"], 256 * MIB)
        require(segment.get("audit_id") == audit_id and segment.get("index_sha256") == INDEX_SHA256,
                "Checkpoint belongs to a different code/index contract")
        for row in segment["results"]:
            merge_result(results, row, references)
        if i % 20 == 0:
            print(f"Restored {i}/{len(names)} verified checkpoint segments; {len(results):,} case dispositions.", flush=True)
    return results


def export_results(local, bundle, results, audit_meta, config):
    dest = local / ("results_" + stamp() + "_" + uuid.uuid4().hex[:8])
    dest.mkdir()
    ordered = [results[k] for k in sorted(results)]
    blockers = [e for e in audit_meta.get("errors", []) if e.get("kind") not in
                {"time_budget", "timeout", "os_error", "worker_exited"}]
    blocked = bool(blockers) or audit_meta.get("owned_readers_stopped") is not True
    report = summarize(bundle["run_inventory"], ordered, dest,
                       config={"planned_repetitions_per_group": 10, "bootstrap_draws": 10000,
                               "bootstrap_seed": 20261221, "reporting_id": "Cartpole_Muzero",
                               "campaign_id": "muzero_cartpole_neural_reuse_v3", "audit_blocked": blocked})
    # Include all candidates, so not-yet-read records are explicit, not absent zeros.
    ledger = dest / "case_verification_ledger.jsonl.gz"
    unresolved = []
    with ledger.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as f:
            for ref in bundle["index"]:
                r = results.get(index_key(ref)) or failure_result(ref, "unresolved_pending", "not_visited_in_completed_sessions")
                f.write(canonical(r) + b"\n")
                if not r["status"].startswith("verified_"):
                    unresolved.append({**ref, "verification_status": r["status"], "reason_codes": r["reason_codes"]})
    with gzip.open(dest / "unresolved_reference_index.csv.gz", "wt", newline="", encoding="utf-8") as f:
        fields = list(bundle["index"][0]) + ["verification_status", "reason_codes"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in unresolved:
            w.writerow({**r, "reason_codes": json.dumps(r["reason_codes"])})
    retryable = sum(r["status"] in TRANSIENT for r in results.values())
    audit_meta.update(total_candidates=len(bundle["index"]), cases_with_disposition=len(results),
                      unresolved_candidates=len(unresolved), verified_classified_candidates=len(bundle["index"]) - len(unresolved),
                      pending_candidates=len(bundle["index"]) - len(results),
                      automatically_retryable_candidates=retryable,
                      status=("audit_halted_review_required" if blocked else
                              "complete_verified_target_scope" if not unresolved else
                              "partial_verification" if retryable else
                              "complete_audit_with_unresolved_records" if len(results) == len(bundle["index"]) else "partial_verification"))
    write_json(dest / "VERIFICATION_RECEIPT.json", audit_meta)
    zip_path = local / ("Cartpole_Matched_S8_3_" + stamp() + "_" + uuid.uuid4().hex[:8] + ".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(dest.iterdir()):
            z.write(p, p.name, compress_type=zipfile.ZIP_STORED if p.suffix == ".gz" else zipfile.ZIP_DEFLATED)
    return zip_path, audit_meta, report


def run(config=None):
    config = dict(config or {})
    workers = config.get("workers", 4)
    minutes = config.get("session_minutes", 360)
    require(type(workers) is int and 1 <= workers <= 8, "workers must be1–8")
    require(type(minutes) in (int, float) and 10 <= minutes <= 1200, "session_minutes must be10–1200")
    source = config.get("source_root", SOURCE_ROOT)
    output = config.get("output_root", OUTPUT_ROOT)
    local = Path(config.get("local_root", "/content/cartpole_matched_verification_v1"))
    paths = [PurePosixPath(str(x)) for x in (local, source, output)]
    require(all(p.is_absolute() and ".." not in p.parts for p in paths), "Audit paths must be absolute without traversal")
    require(not paths[0].is_relative_to(PurePosixPath("/content/drive")), "Local scratch must not be on Drive")
    require(all(not paths[0].is_relative_to(p) and not p.is_relative_to(paths[0]) for p in paths[1:]),
            "Local scratch cannot overlap or contain source/output roots")
    # Before any local write, reject symlinked ancestors. Stop at the first
    # missing ancestor; the bounded I/O helper repeats root/path validation.
    cursor = Path(local.anchor)
    for part in local.parts[1:]:
        cursor = cursor / part
        try:
            mode = cursor.lstat().st_mode
        except FileNotFoundError:
            break
        import stat
        require(not stat.S_ISLNK(mode), "Local scratch may not traverse symlinks")
    local.mkdir(parents=True, exist_ok=True)
    # Exclusive local process lock; no source or cross-account lock mutations.
    lock = local / "ACTIVE_AUDIT.lock"
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise RuntimeError("An audit lock exists in this local runtime. Do not start concurrent notebooks. If the prior process is confirmed stopped, choose a new local_root; Drive checkpoints are unaffected.")
    try:
        os.write(lock_fd, canonical({"pid": os.getpid(), "created_at": stamp()})); os.close(lock_fd)
        with BoundedIO(source, local / "publisher_cache", output_root=output,
                       timeout_seconds=config.get("read_timeout_seconds", 45)) as outio:
            return _run(config, local, outio, workers, minutes)
    finally:
        active = any(t.name.startswith("cartpole_matched_reader_") and t.is_alive()
                     for t in threading.enumerate())
        if not active and not config.get("_cleanup_uncertain"):
            lock.unlink(missing_ok=True)


def _run(config, local, outio, workers, minutes):
    bundle = prepare(config, local, outio)
    scripts = code_hashes()
    audit_id = digest({"index": INDEX_SHA256, "inventory": INVENTORY_SHA256, "scripts": scripts})
    checkpoint_dir = "checkpoints/" + audit_id
    refs = {index_key(r): r for r in bundle["index"]}
    results = restore(outio, checkpoint_dir, audit_id, refs)
    pending = [r for r in bundle["index"] if index_key(r) not in results
               or results[index_key(r)]["status"] in TRANSIENT
               or (config.get("retry_unavailable", False) and not results[index_key(r)]["status"].startswith("verified_"))]
    groups = collections.defaultdict(list)
    for r in pending:
        groups[r["source_store"]].append(r)
    store_groups = sorted(groups.values(), key=lambda g: (ORDER[g[0]["framework"]], g[0]["condition"], g[0]["tester_rep"]))
    print(f"Pinned index:58,595 candidates /160 runs /75,800 eligible injected tests. Restored:{len(results):,}; queued:{len(pending):,}.", flush=True)
    print(f"Output folder:{outio.config['output_root']}", flush=True)
    print("Data-only audit: no training, inference, test execution, or input-overlap recomputation.", flush=True)
    start = time.monotonic()
    session_deadline = start + minutes * 60
    budget = SessionBudget(session_deadline - 120, int(config.get("max_session_read_gib", 50) * 1024**3))
    stop = threading.Event()
    jobs, events = queue.Queue(), queue.Queue(maxsize=256)
    for g in store_groups:
        jobs.put(g)
    errors = []
    def worker(i):
        cache = local / ("source_cache_" + str(i))
        try:
            with BoundedIO(config.get("source_root", SOURCE_ROOT), cache,
                           timeout_seconds=config.get("read_timeout_seconds", 45)) as client:
                reader = Reader(client, budget)
                while not stop.is_set():
                    try:
                        g = jobs.get_nowait()
                    except queue.Empty:
                        break
                    emitted = set()
                    def emit(r):
                        emitted.add(index_key(r)); events.put(("result", r))
                    try:
                        audit_store(g, reader, cache, stop, emit)
                    except IOFailure as exc:
                        if exc.kind not in {"missing", "too_large"}:
                            stop.set()
                        if exc.kind == "worker_unreaped":
                            config["_cleanup_uncertain"] = True
                        # An unavailable frozen store/chunk leaves every still
                        # unvisited case in this store explicitly unresolved.
                        for ref in g:
                            if index_key(ref) not in emitted:
                                emit(failure_result(ref, "unresolved_io_" + exc.kind, str(exc)))
                        if exc.kind not in {"missing", "too_large"}:
                            events.put(("error", {"kind": exc.kind, "message": str(exc)}))
                    except Exception as exc:
                        stop.set(); events.put(("error", {"kind": "integrity_or_verification_error", "message": str(exc)}))
                    finally:
                        jobs.task_done()
        except IOFailure as exc:
            if exc.kind == "worker_unreaped":
                config["_cleanup_uncertain"] = True
            stop.set(); events.put(("error", {"kind": exc.kind, "message": str(exc)}))
        except Exception as exc:
            stop.set(); events.put(("error", {"kind": "worker_failure", "message": str(exc)}))
        finally:
            events.put(("done", i))
    threads = [threading.Thread(target=worker, args=(i,), daemon=False,
                                name="cartpole_matched_reader_" + str(i)) for i in range(workers)]
    for t in threads:
        t.start()
    batch, checkpoints, done, attempted = [], [], 0, 0
    last_save = last_print = time.monotonic()
    session_id = stamp() + "_" + uuid.uuid4().hex[:8]
    def checkpoint():
        nonlocal batch, last_save
        if not batch:
            return
        path = local / ("segment_" + session_id + "_" + uuid.uuid4().hex[:10] + ".json.gz")
        write_gz(path, {"schema": "cartpole_matched_checkpoint_v1", "audit_id": audit_id,
                        "index_sha256": INDEX_SHA256, "created_at": stamp(), "results": batch})
        rec = outio.publish(path, checkpoint_dir + "/" + path.name, max_bytes=64 * MIB,
                            deadline=session_deadline)
        checkpoints.append(rec); batch = []; last_save = time.monotonic()
    interrupted = False
    checkpoint_disabled = False
    try:
        while done < workers:
            try:
                try:
                    kind, value = events.get(timeout=1)
                except queue.Empty:
                    if not any(t.is_alive() for t in threads) and events.empty():
                        break  # A manual interrupt may consume a done event.
                    kind = None
                if kind == "result":
                    merge_result(results, value, refs); batch.append(value); attempted += 1
                elif kind == "error":
                    errors.append(value)
                elif kind == "done":
                    done += 1
                now = time.monotonic()
                if now >= budget.end:
                    stop.set()
                if stop.is_set():
                    checkpoint_disabled = True  # Drain, then one final save.
                if now - last_print >= 30:
                    elapsed = max(now - start, 0.001)
                    verified = sum(r["status"].startswith("verified_") for r in results.values())
                    print(f"Case dispositions this session:{attempted:,}; verified classifications:{verified:,}/58,595; dispositions:{len(results):,}; read:{budget.bytes / 1024**3:.2f}GiB; elapsed:{elapsed/60:.1f}min.", flush=True)
                    last_print = now
                if (not checkpoint_disabled and batch and (len(batch) >= config.get("checkpoint_cases", 200)
                        or now - last_save >= config.get("checkpoint_seconds", 120))):
                    try:
                        checkpoint()
                    except Exception as exc:
                        stop.set(); errors.append({"kind": "checkpoint_save_failure", "message": str(exc)})
                        checkpoint_disabled = True
            except KeyboardInterrupt:
                interrupted = True; stop.set()
                print("Stopping readers at bounded boundaries; draining and saving completed verification.", flush=True)
            except Exception as exc:
                # Continue draining every producer; never join a worker that is
                # blocked trying to deliver an event to this bounded queue.
                stop.set(); checkpoint_disabled = True
                errors.append({"kind": "dispatch_integrity_error", "message": str(exc)})
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=config.get("read_timeout_seconds", 45) + 6)
        require(not any(t.is_alive() for t in threads), "Reader did not stop; do not start another audit")
    save_error = any(e["kind"] == "checkpoint_save_failure" for e in errors)
    if not save_error:
        try:
            checkpoint()
        except Exception as exc:
            save_error = True; errors.append({"kind": "final_checkpoint_failure", "message": str(exc)})
    meta = {"schema": "cartpole_matched_verification_receipt_v1", "audit_id": audit_id,
            "index_sha256": INDEX_SHA256, "inventory_sha256": INVENTORY_SHA256,
            "review_sha256": REVIEW_SHA256, "code_sha256": scripts,
            "source_root": config.get("source_root", SOURCE_ROOT), "output_root": config.get("output_root", OUTPUT_ROOT),
            "session_id": session_id, "source_files_written": 0, "experiments_executed": 0,
            "input_overlap_recomputed": False, "verification_scope": "artifact_backed_saved_matched_failures_only",
            "all_candidate_records_are_original_injected_failures": True,
            "clean_confirmations_for_injected_nonfailures_not_requested": True,
            "generic_value_sign_separate_from_three_MBRL_specific_faults": True,
            "interrupted_by_user": interrupted, "errors": errors,
            "compressed_source_bytes_read_this_session": budget.bytes,
            "session_seconds": time.monotonic() - start, "new_checkpoint_segments": len(checkpoints),
            "checkpoints_verified_on_Drive": not save_error,
            "owned_readers_stopped": not config.get("_cleanup_uncertain", False)}
    zip_path, meta, report = export_results(local, bundle, results, meta, config)
    delivery = {"status": meta["status"], "local_review_zip": str(zip_path),
                "review_zip_sha256": file_sha(zip_path), "review_zip_bytes": zip_path.stat().st_size,
                "drive_copy_verified": False, "unresolved_candidates": meta["unresolved_candidates"],
                "pending_candidates": meta["pending_candidates"], "audit_id": audit_id,
                "automatically_retryable_candidates": meta["automatically_retryable_candidates"],
                "owned_readers_stopped": meta["owned_readers_stopped"], "errors": errors}
    if not save_error:
        try:
            pub = outio.publish(zip_path, "review_exports/" + zip_path.name, max_bytes=200 * MIB,
                                deadline=session_deadline)
            delivery.update(drive_copy_verified=True, drive_review_zip=pub["path"])
        except Exception as exc:
            delivery["drive_save_error"] = str(exc)
    receipt_path = local / "DELIVERY_RECEIPT.json"
    write_json(receipt_path, delivery)
    print(json.dumps(delivery, indent=2), flush=True)
    if delivery["drive_copy_verified"]:
        print("Upload this one compact results ZIP. Keep the Drive checkpoint folder for resume.", flush=True)
    else:
        print("Drive saving was NOT verified. Preserve/download the local ZIP before disconnecting.", flush=True)
    return {"zip_path": str(zip_path), "receipt_path": str(receipt_path), "delivery": delivery,
            "per_run": report["per_run"], "summary": report["summary"]}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    run(load_json_file(args.config) if args.config else {})
