"""OPTIONAL, bounded, exact-one-file MDPMorph held-out evidence reader.

Pure byte API; this module never opens a source path, writes a file, loads an
experimental module, lists a directory, changes a lock, or starts an experiment.

    report = verify_mdpmorph_bytes(raw_gzip_bytes, guidance_morph_closure_dict)

The caller must pin the supplied frozen guidance JSON itself. The reader checks
the raw compressed SHA-256, payload identity and exact event, original projected
note, threshold asset and omitted-list commitment. It does not replay the entire
source commit chain. The Colab notebook can put its one explicit filesystem read
in a bounded child process and save this returned NEW report separately.
"""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import io
import json
import math
from pathlib import PurePosixPath


MAX_COMPRESSED_BYTES = 8 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 16 * 1024 * 1024
# Taken from chunk 0 of the original SHA-pinned commit manifest; chunk 1 is the
# exact one-event target. This is an adjacent binding, not a full chain replay.
PREVIOUS_CHUNK_SHA256 = "f253149dcf6b012b5e104962c3d7d7def282d492a8efc24e1977527a75685caf"


class HeldoutReadError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise HeldoutReadError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "Duplicate JSON field: " + key)
            result[key] = value
        return result

    def constant(value):
        raise HeldoutReadError("Nonfinite JSON constant: " + value)

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=pairs,
                          parse_constant=constant)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise HeldoutReadError("Invalid UTF-8 JSON payload") from error


def _match_projection(projected, full, path=""):
    if isinstance(projected, dict) and projected.get("__projection_omitted__") is True:
        require(projected["type"] == "list" and isinstance(full, list),
                "Unexpected omitted value type: " + path)
        require(len(full) == projected["length"], "Omitted field length mismatch: " + path)
        require(digest(full) == projected["sha256"], "Omitted field digest mismatch: " + path)
    elif isinstance(projected, dict):
        require(isinstance(full, dict) and set(projected) == set(full),
                "Projected note keys mismatch: " + path)
        for key in projected:
            _match_projection(projected[key], full[key], path + "/" + key)
    elif isinstance(projected, list):
        require(isinstance(full, list) and len(projected) == len(full),
                "Projected list mismatch: " + path)
        for i, (p, f) in enumerate(zip(projected, full)):
            _match_projection(p, f, path + "/" + str(i))
    else:
        require(type(projected) is type(full) and projected == full,
                "Projected note value mismatch: " + path)


def target_from_guidance(guidance):
    """Select the frozen single target; no filesystem access or discovery."""
    targets = guidance["optional_mdpmorph_raw_targets"]
    require(len(targets) == 1, "Expected exactly one preselected raw file")
    target = targets[0]
    candidates = []
    for run in guidance["raw_normalized_evidence"]["runs"]:
        if run["framework"] != "MDPMorph" or run["store_id"] != target["store_id"]:
            continue
        require(run["normalized_record_digest"] == digest({k: v for k, v in run.items()
                                                          if k != "normalized_record_digest"}),
                "Frozen normalized run digest mismatch")
        for wrapper in run["threshold_asset_notes"]:
            p = wrapper["provenance"]
            if p["event_index"] == target["event_index"] and p["raw_chunk_sha256"] == target["raw_chunk_sha256"]:
                candidates.append(wrapper)
    require(len(candidates) == 1, "Target does not uniquely bind to the frozen projected note")
    wrapper = candidates[0]
    require(all(wrapper["provenance"][key] == target[key]
                for key in ("store_id", "event_index", "chunk_index", "raw_chunk_sha256", "segment_sequence")),
            "Target provenance mismatch")
    require(target["omitted_field"]["path"] == "/held_out_results", "Unexpected omitted field target")
    omission = wrapper["record"]["held_out_results"]
    require(all(omission[key] == target["omitted_field"][key]
                for key in ("sha256", "length", "type", "__projection_omitted__")),
            "Omitted target commitment differs from projected note")
    return target, wrapper


def exact_source_path(guidance):
    """Return one explicit original file path; does not test its existence."""
    target, _ = target_from_guidance(guidance)
    index = PurePosixPath(target["index_path"])
    relative = PurePosixPath(target["raw_chunk_path"])
    require(index.is_absolute() and index.name == "commit_manifest.json", "Unexpected source index path")
    require(not relative.is_absolute() and ".." not in relative.parts and relative.parts[0] == "records",
            "Unsafe raw relative path")
    return str(index.parent / relative)


def verify_mdpmorph_bytes(raw_gzip_bytes, guidance, *, max_compressed_bytes=MAX_COMPRESSED_BYTES,
                          max_uncompressed_bytes=MAX_UNCOMPRESSED_BYTES):
    """Verify one already-read byte string; return new evidence, never mutate inputs."""
    require(type(raw_gzip_bytes) is bytes, "Expected raw bytes")
    require(type(max_compressed_bytes) is int and max_compressed_bytes > 0 and
            type(max_uncompressed_bytes) is int and max_uncompressed_bytes > 0,
            "Byte bounds must be positive integers")
    require(len(raw_gzip_bytes) <= max_compressed_bytes, "Compressed file exceeds byte bound")
    target, wrapper = target_from_guidance(guidance)
    raw_sha = hashlib.sha256(raw_gzip_bytes).hexdigest()
    require(raw_sha == target["raw_chunk_sha256"], "Original raw compressed SHA-256 mismatch")
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw_gzip_bytes), mode="rb") as stream:
            payload_bytes = stream.read(max_uncompressed_bytes + 1)
    except (OSError, EOFError) as error:
        raise HeldoutReadError("Invalid or corrupt gzip payload") from error
    require(len(payload_bytes) <= max_uncompressed_bytes, "Decompressed file exceeds byte bound")
    payload = _strict_json(payload_bytes)
    require(isinstance(payload, dict), "Chunk payload must be an object")
    require(payload["identity_hash"] == target["identity_hash"], "Original identity hash mismatch")
    require(type(payload["start_index"]) is int and payload["start_index"] == target["event_index"] == 1,
            "Original note event index mismatch")
    require(payload["previous_hash"] == PREVIOUS_CHUNK_SHA256, "Adjacent predecessor chunk hash mismatch")
    require(isinstance(payload["events"], list) and len(payload["events"]) == 1,
            "The selected raw chunk must contain exactly one event")
    note = payload["events"][0]
    require(note["record_type"] == "note" and note["mechanism"] == "mdpmorph_threshold_asset",
            "Unexpected native note kind")
    _match_projection(wrapper["record"], note)
    require(digest(note["thresholds"]) == target["threshold_asset_digest"], "Threshold asset digest mismatch")
    heldout = note["held_out_results"]
    require(digest(heldout) == target["omitted_field"]["sha256"] and
            len(heldout) == target["omitted_field"]["length"] == 12,
            "Held-out list does not match frozen omission commitment")
    require(note["train_input_count"] == 16 and note["heldout_input_count"] == 4,
            "Unexpected fit/validation split")
    expected_pairs = {(v, i) for v in range(3) for i in range(16, 20)}
    require(all(type(r.get("version")) is int and type(r.get("input_index")) is int for r in heldout),
            "Held-out indices must be integers")
    require({(r["version"], r["input_index"]) for r in heldout} == expected_pairs,
            "Missing, duplicate, or unexpected held-out input/version")
    relations = sorted(note["thresholds"])
    require(len(relations) == 9, "Expected nine native relations")
    totals, alarms, invalid = Counter(), Counter(), Counter()
    detail = []
    for row in heldout:
        version, input_index = row["version"], row["input_index"]
        if row.get("status") == "invalid_trace":
            invalid[version] += 1
            detail.append({"version": version, "input_index": input_index, "status": "invalid_trace"})
            continue
        require(set(row["scores"]) == set(relations) == set(row["alarms"]), "Held-out relation coverage mismatch")
        require(row["truth"] is None, "A recipe must not be promoted to independent truth")
        require(isinstance(row["evidence_ids"], list) and len(row["evidence_ids"]) == 5,
                "Expected one source and four follow-up evidence IDs")
        require((row["recipe"] is None) == (version == 0), "Held-out version/recipe mismatch")
        for mr in relations:
            fit, score, saved_alarm = note["thresholds"][mr], row["scores"][mr], row["alarms"][mr]
            require(type(score) in (int, float) and math.isfinite(score), "Nonfinite held-out score")
            require(fit["direction"] in ("lower", "upper"), "Unknown relation direction")
            expected = score <= fit["threshold"] if fit["direction"] == "lower" else score >= fit["threshold"]
            require(type(saved_alarm) is bool and saved_alarm is expected, "Saved held-out alarm disagrees with threshold")
            totals[(version, mr)] += 1
            alarms[(version, mr)] += saved_alarm
            detail.append({"version": version, "input_index": input_index, "relation": mr,
                           "score": score, "threshold": fit["threshold"], "direction": fit["direction"],
                           "alarm": saved_alarm, "status": "verified"})
    aggregate = []
    for version in range(3):
        for mr in relations:
            n = totals[(version, mr)]
            aggregate.append({"version": version, "role": "reference" if version == 0 else "mutant",
                              "relation": mr, "planned_input_groups": 4, "valid_input_groups": n,
                              "invalid_trace_input_groups": invalid[version], "alarms": alarms[(version, mr)],
                              "observed_alarm_rate_on_valid_groups": alarms[(version, mr)] / n if n else None,
                              "ground_truth_fpr_or_tpr": None})
    return {"version": "pets_mdpmorph_optional_heldout_read_v1", "status": "VERIFIED_EXACT_SAVED_NOTE",
            "source_read_only": True, "source_files_read_by_this_function": 0,
            "source_writes": 0, "lock_operations": 0, "new_experiments_started": False,
            "complete_source_chain_replayed": False, "raw_compressed_sha256": raw_sha,
            "raw_compressed_bytes": len(raw_gzip_bytes), "uncompressed_bytes": len(payload_bytes),
            "note_id": note["note_id"], "event_index": target["event_index"],
            "held_out_results_sha256": digest(heldout), "threshold_asset_digest": digest(note["thresholds"]),
            "all_saved_alarms_match_frozen_thresholds": True,
            "held_out_results": heldout, "relation_details": detail, "relation_summary": aggregate,
            "interpretation": ["Disjoint input partition, four reference and eight mutant input groups.",
                               "Reference alarm rates are empirical, conditional on valid traces and reference correctness assumptions.",
                               "Mutant alarms are not automatically true positives; native truth labels remain undefined.",
                               "This does not establish universal zero FPR or deterministic-policy guarantees for stochastic CEM."]}
