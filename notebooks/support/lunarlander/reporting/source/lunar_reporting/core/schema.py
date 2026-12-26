"""Data-only schema checks for the evaluated MuZero LunarLander campaign.

This module does not import the experiment, deserialize tensors, touch a file,
or repair evidence. Callers supply immutable bytes or decoded dictionaries.
Packed ndarray/tuple/set/mapping tags remain ordinary JSON. Their serialized
values participate in the original source's canonical hashes unchanged.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import re
import zlib
from collections import Counter
from pathlib import PurePosixPath


REPORTING_ID = "Muzero_Lunarlander"
TASK = "muzero_lunarlander"
FRAMEWORKS = [
    "AdaStop", "F-Oracle", "CUSUM-RL", "DLBT", "QD-Testing", "STARLA",
    "Indago", "AlphaTest", "NR-RL", "SBF", "MDPFuzz", "pi-Fuzz", "GMBT",
    "CureFuzz", "RLMutation", "FS", "MDPMorph", "μPRL",
]
CONDITIONS = [
    "clean", "sham", "dynamics_latent_scale", "reward_sign", "value_sign",
    "planner_discount_zero",
]
LEARNING_FRAMEWORKS = frozenset({"F-Oracle", "AlphaTest", "RLMutation", "μPRL"})
# Display aliases never enter scientific identities or checksum calculations.
DISPLAY_ALIASES = {name: name for name in FRAMEWORKS}
DISPLAY_ALIASES["pi-Fuzz"] = "π-Fuzz"
FRAMEWORK_NAME_ALIASES = {
    **{name: name for name in FRAMEWORKS},
    "π-Fuzz": "pi-Fuzz", "muPRL": "μPRL", "MuPRL": "μPRL", "µPRL": "μPRL",
}
MAX_JSON_BYTES = 64 * 1024 * 1024
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX20 = re.compile(r"^[0-9a-f]{20}$")
STATE_PATH = re.compile(r"^states/([0-9]{6,})_([0-9a-f]{64})\.json\.gz$")


class SchemaError(ValueError):
    """Unsupported, ambiguous, malformed, or conflicting saved evidence."""


def _require(condition, message):
    if not condition:
        raise SchemaError(message)


def _integer(value, label, minimum=0):
    _require(type(value) is int and value >= minimum, label + " must be an integer >= " + str(minimum))
    return value


def _hash(value, label="hash"):
    _require(isinstance(value, str) and HEX64.fullmatch(value) is not None,
             label + " must be a lowercase SHA-256 digest")
    return value


def _mapping(value, label):
    _require(isinstance(value, dict), label + " must be a JSON object")
    return value


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise SchemaError("Duplicate JSON object key: " + key)
        result[key] = value
    return result


def _reject_constant(value):
    raise SchemaError("Non-finite JSON constant: " + value)


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise SchemaError("Non-finite JSON number: " + value)
    return number


def _validate_json_tree(value, depth=0):
    """Reject Python-only values before canonicalization, not silently coerce."""
    _require(depth <= 256, "JSON nesting exceeds the supported bound")
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float:
        _require(math.isfinite(value), "Non-finite number in JSON data")
        return
    if type(value) is list:
        for item in value:
            _validate_json_tree(item, depth + 1)
        return
    if type(value) is dict:
        for key, item in value.items():
            _require(type(key) is str, "JSON object keys must be strings")
            _validate_json_tree(item, depth + 1)
        return
    raise SchemaError("Only packed JSON values are supported; got " + type(value).__name__)


def canonical_bytes(value):
    """Match lunar_revision.io.canonical_bytes for already packed JSON data."""
    _validate_json_tree(value)
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise SchemaError("Cannot canonicalize JSON: " + str(exc)) from exc


def digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def decode_json_bytes(data, *, compressed=None, max_uncompressed_bytes=MAX_JSON_BYTES):
    """Strict UTF-8 JSON parser with bounded gzip expansion.

    ``compressed=None`` detects the gzip magic. Use True for an expected .gz
    file. Concatenated gzip members are decoded by gzip and their combined
    uncompressed length is bounded. No pickle or NPY payload is interpreted.
    """
    _require(isinstance(data, (bytes, bytearray, memoryview)), "JSON input must be bytes")
    _integer(max_uncompressed_bytes, "max_uncompressed_bytes", 1)
    _require(compressed is None or type(compressed) is bool, "compressed must be bool or None")
    data = bytes(data)
    _require(len(data) <= max_uncompressed_bytes, "Compressed/input byte bound exceeded")
    is_gzip = data.startswith(b"\x1f\x8b")
    if compressed is None:
        compressed = is_gzip
    if compressed:
        _require(is_gzip, "Expected gzip JSON, but gzip header is absent")
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as stream:
                decoded = stream.read(max_uncompressed_bytes + 1)
        except (OSError, EOFError, ValueError, zlib.error) as exc:
            raise SchemaError("Invalid gzip JSON: " + str(exc)) from exc
        _require(len(decoded) <= max_uncompressed_bytes, "Uncompressed JSON byte bound exceeded")
    else:
        _require(not is_gzip, "Unexpected gzip bytes for an uncompressed JSON document")
        decoded = data
    try:
        value = json.loads(decoded.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys,
                           parse_constant=_reject_constant, parse_float=_finite_float)
    except SchemaError:
        raise
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise SchemaError("Invalid UTF-8 JSON: " + str(exc)) from exc
    _validate_json_tree(value)
    return value


def envelope_payload(envelope):
    _mapping(envelope, "Envelope")
    _require(set(envelope) == {"sha256", "payload"}, "Unexpected envelope fields")
    _hash(envelope["sha256"], "Envelope checksum")
    _require(digest(envelope["payload"]) == envelope["sha256"], "Envelope checksum mismatch")
    return envelope["payload"]


def load_envelope_bytes(data, *, compressed=None, max_uncompressed_bytes=MAX_JSON_BYTES):
    return envelope_payload(decode_json_bytes(data, compressed=compressed,
                                              max_uncompressed_bytes=max_uncompressed_bytes))


def safe_relative_path(value, *, expected_prefix=None):
    """Return an unambiguous POSIX relative file path, without resolving it."""
    _require(type(value) is str and bool(value), "Empty or non-string relative path")
    _require("\\" not in value and "\x00" not in value, "Unsafe path separator or NUL")
    _require(not any(ord(c) < 32 or ord(c) == 127 for c in value), "Control character in path")
    parts = value.split("/")
    _require(not value.startswith("/") and all(p not in {"", ".", ".."} for p in parts),
             "Absolute, empty, or traversing path component")
    _require(":" not in parts[0], "Drive-qualified or URI path is not relative evidence")
    path = PurePosixPath(value)
    _require(not path.is_absolute() and path.as_posix() == value, "Non-canonical relative path")
    if expected_prefix is not None:
        _require(type(expected_prefix) is str and expected_prefix in parts[:1],
                 "Relative path is outside expected prefix " + str(expected_prefix))
    return value


def build_expected_units():
    """The exact evaluated source registry, not inferred from available results."""
    result = []
    for framework in FRAMEWORKS:
        conditions = (["native_learning"] if framework in LEARNING_FRAMEWORKS else
                      ["offline_stationarity"] if framework == "CUSUM-RL" else CONDITIONS)
        for condition in conditions:
            for tester_rep in range(1, 11):
                key = {"framework": framework, "condition": condition, "tester_rep": tester_rep}
                result.append({**key, "unit_id": digest(key)[:20]})
    return result


def validate_expected_units(rows):
    _require(isinstance(rows, list), "Expected units must be a list")
    expected = {row["unit_id"]: row for row in build_expected_units()}
    _require(len(rows) == len(expected) == 830, "Expected registry must contain exactly 830 units")
    seen = set()
    for row in rows:
        _mapping(row, "Expected unit")
        _require(set(row) == {"framework", "condition", "tester_rep", "unit_id"},
                 "Unexpected expected-unit fields")
        _integer(row["tester_rep"], "Tester repetition", 1)
        _require(row["tester_rep"] <= 10, "Tester repetition exceeds ten")
        uid = row["unit_id"]
        _require(isinstance(uid, str) and HEX20.fullmatch(uid) is not None, "Invalid unit ID")
        _require(uid not in seen, "Duplicate expected unit ID: " + uid)
        _require(expected.get(uid) == row, "Expected unit identity/registry mismatch: " + uid)
        seen.add(uid)
    _require(seen == set(expected), "Missing expected units")
    return rows


def validate_manifest(manifest, *, expected_study_id=None, expected_source_id=None):
    """Validate the frozen campaign fingerprint without using transient paths."""
    _mapping(manifest, "Frozen manifest")
    required = {"protocol", "task", "study_id", "source", "scientific_config", "subject_id",
                "subject", "study_fingerprint"}
    _require(set(manifest) == required, "Unexpected frozen manifest fields; review its schema")
    _require(manifest["task"] == TASK, "Frozen manifest is not MuZero LunarLander")
    _require(manifest["protocol"] == "neural_reuse_v3", "Unsupported frozen protocol")
    _require(type(manifest["study_id"]) is str and bool(manifest["study_id"]), "Missing study ID")
    if expected_study_id is not None:
        _require(manifest["study_id"] == expected_study_id, "Different campaign/study ID")
    source = _mapping(manifest["source"], "Source manifest")
    _require(set(source) == {"files", "source_id"}, "Unexpected source manifest fields")
    files = _mapping(source["files"], "Source file hashes")
    _require(bool(files), "Source manifest is empty")
    for path, checksum in files.items():
        safe_relative_path(path)
        _require(path.split("/", 1)[0] in {"src", "vendor"}
                 and path.endswith((".py", ".json")), "Unexpected scientific source member")
        _hash(checksum, "Source member checksum")
    _hash(source["source_id"], "Source ID")
    _require(source["source_id"] == digest(files), "Source ID/file inventory mismatch")
    if expected_source_id is not None:
        _require(source["source_id"] == expected_source_id, "Unexpected executed source identity")
    scientific = _mapping(manifest["scientific_config"], "Scientific configuration")
    _require(scientific.get("task") == TASK and scientific.get("study_id") == manifest["study_id"],
             "Frozen scientific configuration identity mismatch")
    _require(scientific.get("protocol") == manifest["protocol"], "Frozen protocol mismatch")
    _require(scientific.get("frameworks") == FRAMEWORKS, "Frozen framework registry differs")
    _require(scientific.get("conditions") == CONDITIONS, "Frozen component conditions differ")
    _require(type(scientific.get("tester_repetitions")) is int
             and scientific["tester_repetitions"] == 10, "Frozen repetition plan differs")
    subject = _mapping(manifest["subject"], "Subject manifest")
    _require(type(manifest["subject_id"]) is str and bool(manifest["subject_id"]), "Missing subject ID")
    _require(subject.get("subject_id") == manifest["subject_id"], "Subject manifest identity mismatch")
    _mapping(subject.get("identity"), "Subject scientific identity")
    # provenance.canonical_id uses JSON's default ensure_ascii=True, whereas
    # io.digest uses ensure_ascii=False. Preserve both evaluated algorithms.
    _validate_json_tree(subject["identity"])
    subject_digest = hashlib.sha256(json.dumps(
        subject["identity"], sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False).encode("utf-8")).hexdigest()
    _require(manifest["subject_id"] == "muzero_lunarlander_" + subject_digest[:20],
             "Subject ID does not match saved subject identity")
    _hash(manifest["study_fingerprint"], "Study fingerprint")
    fingerprint = digest({k: v for k, v in manifest.items() if k not in {"subject", "study_fingerprint"}})
    _require(fingerprint == manifest["study_fingerprint"], "Frozen study fingerprint mismatch")
    return manifest


def _validate_identity(identity, expected_unit, manifest, validation):
    _mapping(identity, "Unit identity")
    _mapping(expected_unit, "Expected unit")
    keys = {"framework", "condition", "tester_rep", "unit_id"}
    _require(set(expected_unit) == keys, "Expected unit must use the exact four-field registry")
    key = {k: expected_unit[k] for k in ("framework", "condition", "tester_rep")}
    _require(expected_unit["unit_id"] == digest(key)[:20], "Expected unit ID is not canonical")
    _require(any(row == expected_unit for row in build_expected_units()), "Unit is outside the planned registry")
    expected = {
        **expected_unit,
        "task": manifest["task"], "study_id": manifest["study_id"],
        "study_fingerprint": manifest["study_fingerprint"], "subject_id": manifest["subject_id"],
        "source_id": manifest["source"]["source_id"],
    }
    if validation:
        expected["unit_id"] += "_validation"
        expected["role"] = "independent_validation"
    _require(set(identity) == set(expected) | {"worker_assignment"}, "Unexpected unit identity fields")
    for key, value in expected.items():
        _require(type(identity.get(key)) is type(value) and identity[key] == value,
                 "Unit identity differs at " + key)
    assignment = _mapping(identity["worker_assignment"], "Worker assignment")
    _require(set(assignment) == {"worker_count", "worker_index"}, "Unexpected worker assignment fields")
    _integer(assignment["worker_count"], "Worker count", 1)
    _integer(assignment["worker_index"], "Worker index")
    _require(assignment["worker_index"] < assignment["worker_count"], "Worker assignment is out of range")
    return identity


def validate_head(head, expected_unit, manifest, *, validation=False):
    _mapping(head, "Unit head")
    _require(type(validation) is bool, "validation selector must be bool")
    validate_manifest(manifest)
    for field in ("identity", "events", "generation", "algorithm_state", "algorithm_cursor",
                  "rng_state", "complete", "summary", "timing_segments", "invocations"):
        _require(field in head, "Missing head field " + field)
    _validate_identity(head["identity"], expected_unit, manifest, validation)
    _integer(head["generation"], "Head generation", 1)
    _require(type(head["complete"]) is bool, "Head completion must be bool")
    _require(head["summary"] is None or isinstance(head["summary"], dict), "Head summary must be object or null")
    if head["summary"] is None:
        _require(head["complete"] is False, "Complete head has no summary")
    else:
        summary_complete = head["summary"].get("complete", False)
        _require(type(summary_complete) is bool and summary_complete == head["complete"],
                 "Head/summary completion disagreement")
    _require(isinstance(head["events"], list), "Head event references must be a list")
    previous = None
    for i, ref in enumerate(head["events"]):
        _mapping(ref, "Event reference")
        _require(set(ref) == {"index", "hash", "previous_hash", "path"}, "Unexpected event reference fields")
        _require(type(ref["index"]) is int and ref["index"] == i, "Noncontiguous event index")
        _hash(ref["hash"], "Event digest")
        _require(ref["previous_hash"] == previous, "Conflicting event hash chain")
        safe_relative_path(ref["path"], expected_prefix="events")
        _require(ref["path"] == f"events/{i:06d}_{ref['hash']}.json.gz", "Event reference filename mismatch")
        previous = ref["hash"]
    cursor = _integer(head["algorithm_cursor"], "Algorithm cursor")
    _require(cursor <= len(head["events"]), "Algorithm cursor exceeds committed evidence")
    state_ref = head["algorithm_state"]
    if state_ref is None:
        _require(cursor == 0 and head["rng_state"] is None, "Cursor/RNG exists without state payload")
    else:
        safe_relative_path(state_ref, expected_prefix="states")
        match = STATE_PATH.fullmatch(state_ref)
        _require(match is not None and int(match.group(1)) == cursor, "Invalid state checkpoint reference")
    for key in ("timing_segments", "invocations"):
        _require(isinstance(head[key], list) and all(isinstance(x, dict) for x in head[key]),
                 "Head " + key + " must contain JSON objects")
    if "shared_asset_costs" in head:
        _require(isinstance(head["shared_asset_costs"], list), "Shared costs must be a list")
    canonical_bytes(head)  # Reject non-JSON/non-finite direct dictionary callers too.
    return head


def validate_state(state_payload, head):
    ref = head.get("algorithm_state")
    cursor = head.get("algorithm_cursor")
    _integer(cursor, "Algorithm cursor")
    if ref is None:
        _require(state_payload is None and cursor == 0 and head.get("rng_state") is None,
                 "State payload is inconsistent with absent head reference")
        return None
    _mapping(state_payload, "State payload")
    _require(set(state_payload) == {"identity_hash", "cursor", "prefix_hash", "state", "rng_state"},
             "Unexpected state payload fields")
    _require(state_payload["identity_hash"] == digest(head["identity"]), "State belongs to another unit")
    _require(type(state_payload["cursor"]) is int and state_payload["cursor"] == cursor,
             "State cursor differs from head")
    _require(cursor <= len(head["events"]), "State cursor exceeds committed evidence")
    expected_prefix = head["events"][cursor - 1]["hash"] if cursor else None
    _require(state_payload["prefix_hash"] == expected_prefix, "State points to another event prefix")
    _require(digest(state_payload["rng_state"]) == digest(head.get("rng_state")), "State/head RNG mismatch")
    safe_relative_path(ref, expected_prefix="states")
    _require(ref == f"states/{cursor:06d}_{digest(state_payload)}.json.gz", "State filename/content mismatch")
    return state_payload


def validate_event(event_payload, reference, index, identity):
    _mapping(event_payload, "Event payload")
    _mapping(reference, "Event reference")
    _mapping(identity, "Unit identity")
    _integer(index, "Event index")
    _require(set(event_payload) == {"identity_hash", "index", "previous_hash", "event"},
             "Unexpected event payload fields")
    _require(type(event_payload["index"]) is int and event_payload["index"] == index,
             "Event index differs from committed reference")
    _require(type(reference.get("index")) is int and reference["index"] == index,
             "Reference index differs")
    _hash(reference.get("hash"), "Event reference digest")
    safe_relative_path(reference.get("path"), expected_prefix="events")
    _require(reference["path"] == f"events/{index:06d}_{reference['hash']}.json.gz",
             "Event filename/reference mismatch")
    _require(digest(event_payload) == reference["hash"], "Event payload digest mismatch")
    _require(event_payload["identity_hash"] == digest(identity), "Event belongs to another unit")
    _require(event_payload["previous_hash"] == reference.get("previous_hash"), "Event previous hash differs")
    if index == 0:
        _require(event_payload["previous_hash"] is None, "First event has a previous hash")
    else:
        _hash(event_payload["previous_hash"], "Previous event digest")
    event = _mapping(event_payload["event"], "Event record")
    record_type = event.get("record_type")
    if identity.get("role") == "independent_validation":
        _require(record_type == "counterfactual", "Non-counterfactual in independent validation")
    else:
        _require(record_type in {"episode", "decision"}, "Unsupported primary event record type")
    if record_type == "episode":
        request = _mapping(event.get("request"), "Episode request")
        result = _mapping(event.get("result"), "Episode result")
        _hash(event.get("request_hash"), "Episode request hash")
        _require(digest(request) == event["request_hash"], "Episode request hash mismatch")
        _require(result.get("request_hash") == event["request_hash"], "Result/request hash disagreement")
        attempt = _integer(result.get("physical_index"), "Episode physical index", 1)
        _hash(result.get("episode_id"), "Episode identity")
        _require(result["episode_id"] == digest({"identity": identity, "request": event["request_hash"],
                                                 "attempt": attempt}), "Episode identity mismatch")
    elif record_type == "decision":
        decision = _mapping(event.get("decision"), "Native decision")
        for key in ("native_alarm", "truth"):
            _require(decision.get(key) is None or type(decision[key]) is bool,
                     "Native " + key + " must be bool or null")
    elif record_type == "counterfactual":
        _hash(event.get("fault_episode_id"), "Matched faulty episode identity")
        _hash(event.get("input_id"), "Matched input identity")
        _mapping(event.get("clean"), "Matched clean result")
        for key in ("actual_reset_match", "external_truth_eligible"):
            _require(type(event.get(key)) is bool, "Matched " + key + " must be bool")
        for key in ("induced_failure", "inherited_failure"):
            _require(event.get(key) is None or type(event[key]) is bool,
                     "Matched " + key + " must be bool or null")
    return event_payload


def classify_summary(summary, *, head_complete=None):
    """Keep execution status separate from the validity of native outcomes.

    Native counters below are *record counts*, not independent observations.
    They do not replace claim-specific audit, sequential-look deduplication, or
    shared-native-asset deduplication. ``native_outcome_valid`` is never inferred
    from a completion flag and is therefore always None in this schema layer.
    """
    if summary is None:
        summary = {}
    _mapping(summary, "Summary")
    if head_complete is not None:
        _require(type(head_complete) is bool, "Head completion must be bool or None")
    for key in ("complete", "primary_complete"):
        if key in summary:
            _require(type(summary[key]) is bool, "Summary " + key + " must be bool")
    raw_status = summary.get("status")
    _require(raw_status is None or type(raw_status) is str, "Status must be string or null")
    complete = head_complete if head_complete is not None else summary.get("complete")
    if head_complete is not None and "complete" in summary:
        _require(head_complete == summary["complete"], "Head/summary completion disagreement")
    status = raw_status or "unknown"
    if status.startswith("inconclusive"):
        classification = "inconclusive"
    elif status in {"missing_artifact", "incompatible_artifact", "unavailable"}:
        classification = "unavailable"
    elif status in {"not_applicable", "inapplicable"}:
        classification = "inapplicable"
    elif status in {"scientific_precondition_unmet", "baseline_acceptance_precondition_failed"}:
        classification = "precondition_unmet"
    elif status in {"blocked", "validation_blocked", "failed", "process_error"}:
        classification = "failed_or_blocked"
    elif status in {"not_started", "testing_stage_not_selected"}:
        classification = "not_started_or_not_selected"
    elif "pending" in status or "exhausted" in status:
        classification = "pending_or_budget_limited"
    elif complete is True:
        classification = "procedure_complete_outcome_unverified"
    else:
        classification = "unknown_or_incomplete"
    decisions = []
    for key in ("native_decisions", "population_decisions"):
        value = summary.get(key, [])
        _require(isinstance(value, list) and all(isinstance(row, dict) for row in value),
                 key + " must be a list of JSON objects")
        for row in value:
            _require(row.get("native_alarm") is None or type(row["native_alarm"]) is bool,
                     "Native alarm must be bool or null, not a coerced value")
        decisions.extend(value)
    statuses = Counter(str(row.get("status", "not_recorded")) for row in decisions)
    return {
        "raw_status": raw_status,
        "method_status": summary.get("method_status"),
        "reason": summary.get("reason"),
        "execution_complete": complete,
        "primary_complete": summary.get("primary_complete"),
        "outcome_class": classification,
        "native_outcome_valid": None,
        "native_outcome_reason": "Completion is not evidence that a native conclusion is valid; inspect the exact claim and prerequisites.",
        "native_decision_record_count": len(decisions),
        "native_decision_status_record_counts": dict(statuses),
        "native_inconclusive_record_count": sum(str(row.get("status", "")).startswith("inconclusive") for row in decisions),
        "native_alarm_true_record_count": sum(row.get("native_alarm") is True for row in decisions),
        "native_alarm_false_record_count": sum(row.get("native_alarm") is False for row in decisions),
        "native_alarm_unresolved_record_count": sum(type(row.get("native_alarm")) is not bool for row in decisions),
        "record_counts_are_not_independent_sample_sizes": True,
    }
