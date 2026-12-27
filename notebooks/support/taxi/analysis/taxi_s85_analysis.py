"""Read-only S8.5 calculations from a bounded, verified Taxi evidence export.

Only the Python standard library is used.  This module does not import campaign
code, load policies, execute episodes, change source evidence, or infer execution
chronology from CSV order.  ``analyze(package_root)`` creates a new ``results``
directory and refuses to overwrite one that already exists.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path, PurePosixPath
from statistics import fmean


COHORT = ("QD-Testing", "Indago", "MDPFuzz", "GMBT", "CureFuzz")
FAULTS = ("model_transition_repeat", "model_reward_sign",
          "model_premature_terminal", "model_missed_terminal", "planner_successor_min")
CONDITIONS = ("clean", "sham", *FAULTS)
EXPECTED_REPETITIONS = 10
EXPECTED_BUDGET = 1500
HORIZON = 200
EXTRACTION_FORMAT = "taxi-s85-saved-index-extract-v1"
ANALYSIS_SHA256 = "c2b7c18041121ac08168d239aa7757b044eea032e2272c6af0cc72849b326145"
SHA = re.compile(r"[0-9a-f]{64}\Z")
KEYS = {
    "QD-Testing": re.compile(r"episode/search/(0|[1-9][0-9]*)\Z"),
    "MDPFuzz": re.compile(r"episode/search/(0|[1-9][0-9]*)\Z"),
    "CureFuzz": re.compile(r"episode/search/(0|[1-9][0-9]*)\Z"),
    "GMBT": re.compile(r"episode/gmbt/episode_([0-9]{5})\Z"),
    "Indago": re.compile(r"episode/indago/test_([0-9]{5})\Z"),
}
ENVIRONMENT = {"slip_probability": 0, "step_reward": -1, "delivery_reward": 20,
               "illegal_reward": -10, "reward_scale": 1, "safety_monitor": None}
REQUIRED_SOURCES = ("analysis.py", "campaign.py", "experiment_core.py", "study_io.py",
                    "fault_conditions.py", "native_search.py", "search_methods.py",
                    "cure_fuzz.py", "gmbt_taxi.py", "indago_taxi.py")
POPULATION = "all_charged_common_endpoint_primary_subject_executions"
IDENTITY_SCOPE = "semantic_initial_state_projection_under_fixed_200_step_protocol"
METRIC_NAMES = ("jaccard_percent", "clean_containment_percent", "other_containment_percent",
                "multiset_overlap_percent", "total_variation_percent", "sequence_match_percent")
COUNT_METRICS = ("clean_episodes", "other_episodes", "clean_distinct_states", "other_distinct_states",
                 "shared_states", "union_states", "clean_only_states", "other_only_states")
EQUALITY_METRICS = ("state_sets_equal", "frequency_counts_equal", "sequence_equal")
PAIR_SCOPE = "saved_counterfactual_association_not_fresh_reference_execution_audit"


class EvidenceError(ValueError):
    """Malformed or inconsistent evidence; never an instruction to rerun it."""


def _require(value, message):
    if not value:
        raise EvidenceError(message)


def _json_pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "Duplicate JSON member: " + str(key))
        result[key] = value
    return result


def _loads(text):
    return json.loads(text, object_pairs_hook=_json_pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(EvidenceError("Nonfinite JSON: " + value)))


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _no_links(path):
    path = Path(path).absolute()
    for item in (path, *path.parents):
        _require(not item.is_symlink(), "Symbolic links are not accepted: " + str(item))
    return path


def _snapshot(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _read_json(path, expected=None):
    path = _no_links(path)
    _require(path.is_file(), "Required input is not a regular file: " + str(path))
    before = path.stat()
    _require(before.st_size <= 128 * 1024 * 1024, "Unexpectedly large metadata file")
    with path.open("rb") as stream:
        data = stream.read()
        after = os.fstat(stream.fileno())
    _no_links(path)
    current = path.stat()
    actual_hash = hashlib.sha256(data).hexdigest()
    changed = not (_snapshot(before) == _snapshot(after) == _snapshot(current))
    if expected is not None:
        _require(actual_hash == expected.get("sha256") and len(data) == expected.get("bytes")
                 and current.st_size == expected.get("bytes"), "Pinned metadata content or size differs: " + path.name)
    elif changed:
        # The small outer receipt has no external byte pin. If its metadata moves,
        # require a second identical content read rather than infer corruption from
        # a one-second Drive timestamp change.
        with path.open("rb") as stream:
            _require(hashlib.sha256(stream.read()).hexdigest() == actual_hash, "Outer extraction receipt changed while reading")
        _no_links(path)
    return _loads(data), {"path": str(path.name), "sha256": actual_hash, "size_bytes": len(data),
                         "metadata_changed_during_read": changed, "content_verified_against_saved_pin": expected is not None}


class _HashReader(io.RawIOBase):
    def __init__(self, raw):
        self.raw = raw
        self.hasher = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, target):
        value = self.raw.read(len(target))
        self.hasher.update(value)
        target[:len(value)] = value
        return len(value)


def _jsonl(path, receipts, expected, file_pin):
    """Hash compressed bytes in the same sequential read used for JSON lines."""
    path = _no_links(path)
    _require(path.is_file(), "Required input is not a regular file: " + str(path))
    before = path.stat()
    _require(before.st_size == expected.get("output_bytes") == file_pin.get("bytes"), "Pinned compact-index size differs")
    _require(expected.get("output_sha256") == file_pin.get("sha256"), "Compact-index receipt pins disagree")
    rows, previous, groups = 0, -1, Counter()
    started = last_progress = time.monotonic()
    every = 25000 if expected["kind"] == "pairs" else 100000
    with path.open("rb") as raw:
        hashed = _HashReader(raw)
        with io.BufferedReader(hashed) as buffered:
            with gzip.GzipFile(fileobj=buffered, mode="rb") as zipped:
                with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as text:
                    for line in text:
                        _require(len(line) <= 16 * 1024 * 1024, "Unexpectedly large JSONL row")
                        row = _loads(line)
                        _require(isinstance(row, dict), "JSONL row is not an object")
                        position = _integer(row.get("_index_record"))
                        _require(position > previous, "Source CSV positions are missing, duplicated, or reordered")
                        previous = position
                        rows += 1
                        groups[_path_key(_row_key(row, expected["kind"] == "pairs"))] += 1
                        current_time = time.monotonic()
                        if rows % every == 0 or current_time - last_progress >= 15:
                            print(f"S8.5 {expected['kind']}: {rows:,}/{expected['selected_rows']:,} selected rows checked; {current_time-started:.0f}s.", flush=True)
                            last_progress = current_time
                        yield row
        after = os.fstat(raw.fileno())
    _no_links(path)
    current = path.stat()
    actual_hash = hashed.hasher.hexdigest()
    _require(actual_hash == expected["output_sha256"] and current.st_size == expected["output_bytes"],
             "Pinned compact-index content or size differs: " + path.name)
    _require(rows == expected["selected_rows"] and dict(groups) == expected.get("selected_counts"),
             "Compact-index selected row counts differ from extraction receipt")
    receipts.append({"path": "inputs/" + path.name, "sha256": actual_hash,
                     "size_bytes": before.st_size, "selected_rows": rows,
                     "metadata_changed_during_read": not (_snapshot(before) == _snapshot(after) == _snapshot(current)),
                     "content_verified_against_saved_pin": True})


def _integer(value):
    if type(value) is int:
        _require(value >= 0, "Expected a nonnegative integer")
        return value
    _require(isinstance(value, str) and re.fullmatch(r"(?:0|[1-9][0-9]*)", value) is not None,
             "Expected a nonnegative integer")
    return int(value)


def _boolean(value):
    if type(value) is bool:
        return value
    _require(value in ("True", "False", "true", "false"), "Expected a Boolean")
    return value in ("True", "true")


def _number(value):
    _require(not isinstance(value, bool), "Boolean used as a number")
    number = float(value)
    _require(math.isfinite(number), "Expected a finite number")
    return number


def _nested(value):
    return _loads(value) if isinstance(value, str) else value


def _null(value):
    return value is None or value in ("", "None", "null")


def _standard_environment(value):
    value = _nested(value)
    if not isinstance(value, dict) or set(value) != set(ENVIRONMENT):
        return False
    for key, expected in ENVIRONMENT.items():
        if expected is None:
            if value[key] is not None:
                return False
        elif isinstance(value[key], bool) or not isinstance(value[key], (float, int)) or value[key] != expected:
            return False
    return True


def _row_key(row, counterfactual=False):
    framework = row.get("framework_under_validation") if counterfactual else row.get("framework")
    return framework, row.get("condition"), _integer(row.get("run"))


def _path_key(key):
    return "|".join(map(str, key))


def _identity(key):
    return dict(zip(("framework", "condition", "run"), key))


def _reset_states():
    return {state for state in range(500) if (state // 4) % 5 < 4 and (state // 4) % 5 != state % 4}


def _validate_metadata(metadata):
    _require(isinstance(metadata, dict), "Metadata is not an object")
    config = metadata["config"]
    manifest = metadata["campaign_manifest"]
    _require(manifest["fingerprint"] == _digest(manifest["definition"]), "Campaign manifest fingerprint mismatch")
    _require(config == manifest["definition"]["config"], "Configuration differs from the frozen campaign")
    _require(config.get("study_id") == "taxi_complete_v1" and config.get("task") == "taxi"
             and config.get("agent") == "dynaq" and config.get("profile") == "full", "Wrong study contract")
    _require(config.get("repetitions") == EXPECTED_REPETITIONS and config.get("budget") == EXPECTED_BUDGET,
             "This S8.5 analysis requires the declared full-study repetition/budget contract")
    _require(config.get("conditions") == list(CONDITIONS), "Unexpected condition set or order")
    frameworks = config.get("frameworks")
    _require(isinstance(frameworks, list) and len(frameworks) == 18 and len(set(frameworks)) == 18
             and set(COHORT).issubset(frameworks), "Expected all eighteen declared frameworks")
    specification = manifest["definition"].get("specification", {})
    _require(specification.get("horizon") == HORIZON and set(specification.get("reset_states", [])) == _reset_states(),
             "The frozen Taxi reset domain or horizon differs")
    _require(config.get("statistics", {}).get("fixed_horizon") == HORIZON, "Statistics horizon differs")
    for framework in COHORT:
        settings = config.get("methods", {}).get(framework, {})
        _require(settings.get("budget", EXPECTED_BUDGET) == EXPECTED_BUDGET
                 and settings.get("horizon", HORIZON) == HORIZON, "Incompatible cohort protocol: " + framework)
    source = metadata.get("source_verification", {})
    _require(source.get("status") == "verified_against_campaign_manifest", "Source verification is unavailable")
    for filename in REQUIRED_SOURCES:
        actual = source.get("hashes", {}).get(filename)
        _require(isinstance(actual, str) and SHA.fullmatch(actual) is not None
                 and actual == manifest["definition"].get("sources", {}).get(filename),
                 "Source verification is missing or differs: " + filename)
    contract = metadata.get("analysis_contract", {})
    _require(contract.get("analysis_id") == "analysis_completed_campaign_v6", "Wrong saved analysis")
    for name, filename in (("episode", "episode_index.csv.gz"), ("pair", "matched_counterfactuals.csv.gz")):
        index = contract.get("index_outputs", {}).get(name, {})
        _require(index.get("filename") == filename and isinstance(index.get("sha256"), str)
                 and SHA.fullmatch(index["sha256"]) is not None and _integer(index.get("rows")) > 0,
                 "Missing full-index provenance: " + name)
        kind = "episodes" if name == "episode" else "pairs"
        extracted = metadata.get("index_extraction_receipts", {}).get(kind, {})
        _require(extracted.get("format") == EXTRACTION_FORMAT and extracted.get("kind") == kind
                 and extracted.get("source_sha256") == index["sha256"]
                 and extracted.get("source_rows") == index["rows"], "Compact extraction is not bound to the saved full index")
        _require(isinstance(extracted.get("output_sha256"), str) and SHA.fullmatch(extracted["output_sha256"]) is not None
                 and _integer(extracted.get("output_bytes")) > 0 and _integer(extracted.get("selected_rows")) >= 0
                 and isinstance(extracted.get("selected_counts"), dict)
                 and sum(_integer(value) for value in extracted["selected_counts"].values()) == extracted["selected_rows"],
                 "Compact extraction has invalid output pins/counts")
    runs, duplicate_runs = {}, set()
    for row in metadata.get("run_metrics", []):
        key = _row_key(row)
        if key in runs:
            duplicate_runs.add(key)
        runs[key] = row
    catalogue, duplicate_catalogue = {}, set()
    for row in metadata.get("fault_catalogue", []):
        key = row.get("condition"), _integer(row.get("run"))
        if key in catalogue:
            duplicate_catalogue.add(key)
        catalogue[key] = row
    return runs, duplicate_runs, catalogue, duplicate_catalogue


def _subject(metadata, key, counterfactual=False):
    collection = "counterfactual_subjects" if counterfactual else "subjects"
    checks = "counterfactual_subject_checks" if counterfactual else "subject_checks"
    value = metadata.get(collection, {}).get(_path_key(key))
    check = metadata.get(checks, {}).get(_path_key(key), {})
    _require(isinstance(value, dict) and check.get("status") == "ok", collection + " unavailable")
    _require(isinstance(check.get("sha256"), str) and SHA.fullmatch(check["sha256"]) is not None,
             "Subject read checksum is absent")
    _require(check.get("historical_pin") is counterfactual, "Subject historical-pin scope differs")
    definition = value.get("definition")
    _require(isinstance(definition, dict) and value.get("fingerprint") == _digest(definition), "Subject fingerprint mismatch")
    framework = ("CounterfactualValidation_" if counterfactual else "") + key[0]
    expected = {"fingerprint": metadata["campaign_manifest"]["fingerprint"], "framework": framework,
                "condition": key[1], "run": key[2]}
    _require(definition.get("identity") == expected, "Subject identity differs from campaign/unit")
    for field_name in ("primary_q_sha256", "reference_q_sha256"):
        _require(isinstance(definition.get(field_name), str) and SHA.fullmatch(definition[field_name]) is not None,
                 "Subject policy identity missing")
    if not counterfactual:
        _require(isinstance(definition.get("training_id"), str) and SHA.fullmatch(definition["training_id"]) is not None,
                 "Native subject training identity missing")
        _integer(definition.get("training_seed"))
    return definition


@dataclass
class Unit:
    key: tuple
    run: dict | None
    subject: dict | None = None
    errors: Counter = field(default_factory=Counter)
    sequence_errors: Counter = field(default_factory=Counter)
    rows: int = 0
    episodes: dict = field(default_factory=dict)
    record_keys: set = field(default_factory=set)
    frequencies: Counter = field(default_factory=Counter)
    failures: Counter = field(default_factory=Counter)
    roles: Counter = field(default_factory=Counter)
    role_frequencies: dict = field(default_factory=lambda: defaultdict(Counter))
    sequence: dict = field(default_factory=dict)
    seeds: set = field(default_factory=set)

    @property
    def valid(self):
        return not self.errors


def _prepare_units(metadata, runs, duplicate_runs):
    units = {}
    for framework in COHORT:
        for condition in CONDITIONS:
            for repetition in range(1, EXPECTED_REPETITIONS + 1):
                key = framework, condition, repetition
                unit = Unit(key, runs.get(key))
                if key in duplicate_runs:
                    unit.errors["duplicate_run_metrics"] += 1
                try:
                    unit.subject = _subject(metadata, key)
                    _require(unit.run is not None, "run_metrics missing")
                    _require(_boolean(unit.run["complete"]), "run_metrics incomplete")
                    _require(_boolean(unit.run.get("primary_eligible"))
                             and unit.run.get("comparison_group") == "initial_state_search", "run_metrics is outside the declared comparison cohort")
                    _require(unit.run.get("task") == "taxi" and unit.run.get("agent") == "dynaq"
                             and unit.run.get("environment") == "Taxi-v3", "run_metrics task identity mismatch")
                    _require(unit.run.get("primary_q_sha256") == unit.subject["primary_q_sha256"], "run_metrics policy mismatch")
                except (EvidenceError, KeyError, TypeError, ValueError) as error:
                    unit.errors["metadata: " + str(error)] += 1
                units[key] = unit
    return units


def _consume_episode(row, unit, domain):
    unit.rows += 1
    role = row.get("role")
    unit.roles[str(role)] += 1
    try:
        _require(row.get("task") == "taxi" and row.get("agent") == "dynaq" and row.get("environment") == "Taxi-v3",
                 "episode task identity mismatch")
        _require(unit.subject is not None, "verified subject unavailable")
        _require(row.get("q_sha256") == unit.subject["primary_q_sha256"], "episode policy hash differs")
        _require(row.get("policy_origin") == "primary_subject" and _boolean(row.get("primary_subject")), "not primary subject")
        _require(_boolean(row.get("common_endpoint_eligible")), "not common-endpoint eligible")
        _require(isinstance(role, str) and bool(role) and not role.startswith("auxiliary")
                 and "counterfactual" not in role, "unsupported role")
        _require(_null(row.get("attack")), "attack is present")
        _require(_standard_environment(row.get("environment_settings")), "nonstandard environment")
        _require(_integer(row.get("setup_steps")) == 0, "setup actions are present")
        steps = _integer(row.get("steps"))
        _require(0 < steps <= HORIZON and _integer(row.get("policy_steps")) == steps, "invalid policy length")
        start = _integer(row.get("start_state"))
        _require(start in domain, "start outside the declared 300-state reset domain")
        failure = _boolean(row.get("task_failure"))
        labels = _nested(row.get("failure_types"))
        _require(isinstance(labels, list) and all(isinstance(label, str) and label for label in labels)
                 and (failure or not labels), "failure symptoms contradict the episode outcome")
        seed = _integer(row.get("seed"))
        episode_id, record_key = row.get("episode_id"), row.get("record_key")
        _require(isinstance(episode_id, str) and SHA.fullmatch(episode_id) is not None, "invalid episode ID")
        _require(isinstance(record_key, str) and bool(record_key), "missing record key")
        _require(episode_id not in unit.episodes, "duplicate episode ID")
        _require(record_key not in unit.record_keys, "duplicate record key")
        unit.episodes[episode_id] = (start, failure, seed, tuple(sorted(set(labels))))
        unit.record_keys.add(record_key)
        unit.frequencies[start] += 1
        unit.failures[start] += int(failure)
        unit.role_frequencies[role][start] += 1
        unit.seeds.add(seed)
        match = KEYS[unit.key[0]].fullmatch(record_key)
        if match is None:
            unit.sequence_errors["unexpected logical key syntax"] += 1
        else:
            index = int(match.group(1))
            if index in unit.sequence:
                unit.sequence_errors["duplicate logical index"] += 1
            unit.sequence[index] = start
    except (EvidenceError, KeyError, TypeError, ValueError) as error:
        unit.errors[str(error)] += 1


def _finish_units(units):
    for unit in units.values():
        if unit.rows != EXPECTED_BUDGET or len(unit.episodes) != EXPECTED_BUDGET:
            unit.errors["episode count does not match the full charged budget"] += 1
        if set(unit.sequence) != set(range(EXPECTED_BUDGET)):
            unit.sequence_errors["logical indexes do not cover the complete budget"] += 1
        for state, occurrences in unit.frequencies.items():
            if unit.failures[state] not in (0, occurrences):
                unit.errors["inconsistent Boolean outcomes for one state under the declared deterministic protocol"] += 1
        if unit.run is None:
            continue
        try:
            for name in ("actual_executions", "common_subject_episodes"):
                _require(_integer(unit.run[name]) == unit.rows == EXPECTED_BUDGET, "run_metrics " + name + " mismatch")
            failures = sum(unit.failures.values())
            _require(_integer(unit.run["common_task_failures"]) == failures, "run_metrics failure count mismatch")
            _require(math.isclose(_number(unit.run["failure_rate"]), failures / EXPECTED_BUDGET,
                                 rel_tol=1e-10, abs_tol=1e-12), "run_metrics failure rate mismatch")
            if unit.run.get("distinct_failing_starts") not in (None, ""):
                _require(_number(unit.run["distinct_failing_starts"]) == sum(value > 0 for value in unit.failures.values()),
                         "run_metrics distinct failing starts mismatch")
        except (EvidenceError, KeyError, TypeError, ValueError) as error:
            unit.errors[str(error)] += 1


def _match(clean, other, catalogue, duplicate_catalogue):
    errors = []
    if not clean.valid:
        errors.append("clean unit ineligible")
    if not other.valid:
        errors.append("other unit ineligible")
    try:
        left, right = clean.subject, other.subject
        _require(left is not None and right is not None, "verified native subjects unavailable")
        _require(clean.key[0] == other.key[0] and clean.key[2] == other.key[2], "training-identity match has an inconsistent run/framework label")
        _require(left["training_id"] == right["training_id"] and left["training_seed"] == right["training_seed"],
                 "source training identity/seed differs")
        _require(left["reference_q_sha256"] == left["primary_q_sha256"]
                 and right["reference_q_sha256"] == left["primary_q_sha256"], "matched clean-reference policy differs")
        if other.key[1] == "sham":
            _require(right["primary_q_sha256"] == left["primary_q_sha256"], "sham policy differs from clean")
        ck, ok = ("clean", clean.key[2]), (other.key[1], other.key[2])
        _require(ck not in duplicate_catalogue and ok not in duplicate_catalogue, "duplicate condition catalogue entry")
        c, x = catalogue.get(ck), catalogue.get(ok)
        _require(c is not None and x is not None, "condition catalogue entry missing")
        _require(c.get("training_id") == x.get("training_id") == left["training_id"], "catalogue training identity differs")
        ch, xh = _nested(c.get("source_component_hashes")), _nested(x.get("source_component_hashes"))
        required = {"q", "model_next_state", "model_reward", "model_terminated", "observation_counts", "planning_counts", "observed_pairs"}
        _require(isinstance(ch, dict) and set(ch) == required and ch == xh
                 and all(isinstance(value, str) and SHA.fullmatch(value) is not None for value in ch.values()),
                 "catalogue source components differ or are incomplete")
        clean_path = c.get("state_path")
        _require(isinstance(clean_path, str) and c.get("reference_state_path") == clean_path
                 and x.get("reference_state_path") == clean_path, "catalogue clean-reference path differs")
        suffix = ("conditions", f"block_{clean.key[2]:02d}", "clean", "state.json.gz")
        _require(PurePosixPath(clean_path).parts[-4:] == suffix, "catalogue clean-reference block path differs")
        _require(c.get("fault_instance_id") == f"block_{clean.key[2]:02d}/clean"
                 and x.get("fault_instance_id") == f"block_{other.key[2]:02d}/{other.key[1]}", "catalogue fault instance identity differs")
        _require(_integer(c.get("planning_updates")) == _integer(x.get("planning_updates")), "planning exposure lengths differ")
    except (EvidenceError, KeyError, TypeError, ValueError) as error:
        errors.append(str(error))
    return errors


def _metrics(left, right, left_sequence=None, right_sequence=None):
    _require(all(type(value) is int and value > 0 for value in (*left.values(), *right.values())),
             "State frequency maps must contain positive integer occurrence counts")
    lset, rset = set(left), set(right)
    common, union = lset & rset, lset | rset
    nl, nr = sum(left.values()), sum(right.values())
    result = {"clean_episodes": nl, "other_episodes": nr, "clean_distinct_states": len(lset),
              "other_distinct_states": len(rset), "shared_states": len(common), "union_states": len(union),
              "clean_only_states": len(lset - rset), "other_only_states": len(rset - lset),
              "state_sets_equal": lset == rset, "frequency_counts_equal": left == right,
              "both_cover_full_reset_domain": lset == rset == _reset_states(),
              "multiset_shared_occurrences": sum(min(left[s], right[s]) for s in union)}
    fractions = {}
    if union:
        fractions["jaccard_percent"] = Fraction(len(common), len(union))
    if lset:
        fractions["clean_containment_percent"] = Fraction(len(common), len(lset))
    if rset:
        fractions["other_containment_percent"] = Fraction(len(common), len(rset))
    if max(nl, nr):
        fractions["multiset_overlap_percent"] = Fraction(sum(min(left[s], right[s]) for s in union), max(nl, nr))
    if nl and nr:
        fractions["total_variation_percent"] = sum((abs(Fraction(left[s], nl) - Fraction(right[s], nr)) for s in union), Fraction()) / 2
        result["total_variation_numerator"] = (sum(abs(left[s] - right[s]) for s in union) if nl == nr else
                                               sum(abs(left[s] * nr - right[s] * nl) for s in union))
        result["total_variation_denominator"] = 2 * nl if nl == nr else 2 * nl * nr
    if left_sequence is not None and right_sequence is not None:
        _require(set(left_sequence) == set(right_sequence) and bool(left_sequence), "Sequence index domains differ")
        fractions["sequence_match_percent"] = Fraction(sum(left_sequence[i] == right_sequence[i] for i in left_sequence), len(left_sequence))
        result["sequence_equal"] = left_sequence == right_sequence
        result["sequence_matching_positions"] = sum(left_sequence[i] == right_sequence[i] for i in left_sequence)
        result["sequence_compared_positions"] = len(left_sequence)
    for name in METRIC_NAMES:
        result[name] = float(fractions[name] * 100) if name in fractions else None
    return result, fractions


def _boundary_rows(identity, metrics, fractions, framework, population=POPULATION):
    rows = []
    for metric, value in fractions.items():
        if value not in (0, 1):
            continue
        saturated = metrics["clean_distinct_states"] == metrics["other_distinct_states"] == 300
        if metric == "total_variation_percent":
            explanation = "identical normalized state frequencies" if value == 0 else "disjoint state-frequency support"
        elif metric == "sequence_match_percent":
            explanation = "no equal state at corresponding logical indexes" if value == 0 else "identical source-defined logical state sequence"
        elif metric == "multiset_overlap_percent":
            explanation = "no shared state occurrences" if value == 0 else "identical state occurrence counts"
        elif value == 0:
            explanation = "disjoint recorded start-state sets"
        elif saturated:
            explanation = "both sets cover the complete 300-state reset domain"
        elif metric == "jaccard_percent":
            explanation = "equal state sets without both covering the complete reset domain"
        else:
            explanation = "one state set is contained in the other; not evidence of domain saturation"
        note = ""
        if framework == "Indago":
            note = "The failure-seeded fixed-history source is compatible with repeated selections; it does not prove the cause of this result."
        elif framework == "GMBT":
            note = "The released-artifact source has disconnected novelty gradients; this limitation is not proof of the cause of this result."
        numerator, denominator, denominator_definition = {
            "jaccard_percent": (metrics["shared_states"], metrics["union_states"], "union of distinct start states"),
            "clean_containment_percent": (metrics["shared_states"], metrics["clean_distinct_states"], "distinct clean start states"),
            "other_containment_percent": (metrics["shared_states"], metrics["other_distinct_states"], "distinct other-arm start states"),
            "multiset_overlap_percent": (metrics["multiset_shared_occurrences"], max(metrics["clean_episodes"], metrics["other_episodes"]), "larger recorded episode count"),
            "total_variation_percent": (metrics.get("total_variation_numerator"), metrics.get("total_variation_denominator"), "twice the common count, or twice the product of unequal counts"),
            "sequence_match_percent": (metrics.get("sequence_matching_positions"), metrics.get("sequence_compared_positions"), "common complete logical-index positions"),
        }[metric]
        rows.append({**identity, "population": population, "metric": metric, "exact_percent": int(value * 100),
                     "metric_numerator": numerator, "metric_denominator": denominator,
                     "denominator_definition": denominator_definition,
                     "exact_fraction_numerator": value.numerator, "exact_fraction_denominator": value.denominator,
                     "clean_episodes": metrics["clean_episodes"], "other_episodes": metrics["other_episodes"],
                     "clean_distinct_states": metrics["clean_distinct_states"], "other_distinct_states": metrics["other_distinct_states"],
                     "shared_states": metrics["shared_states"], "union_states": metrics["union_states"], "domain_saturation": saturated,
                     "observed_explanation": explanation, "source_compatibility_note": note,
                     "intent_or_causal_mechanism_established": False})
    return rows


def _make_comparisons(units, catalogue, duplicate_catalogue):
    comparisons, boundaries, states, roles = [], [], [], []
    clean_candidates = defaultdict(list)
    for unit in units.values():
        if unit.key[1] == "clean" and unit.subject is not None:
            clean_candidates[(unit.key[0], unit.subject["training_id"])].append(unit)
    for values in clean_candidates.values():
        if len(values) != 1:
            for unit in values:
                unit.errors["source training lineage is duplicated across clean blocks"] += 1
    for framework in COHORT:
        for condition in CONDITIONS[1:]:
            for repetition in range(1, EXPECTED_REPETITIONS + 1):
                key = framework, condition, repetition
                other = units[key]
                candidates = clean_candidates.get((framework, other.subject["training_id"]), []) if other.subject else []
                clean = candidates[0] if len(candidates) == 1 else units[(framework, "clean", repetition)]
                errors = _match(clean, other, catalogue, duplicate_catalogue)
                if len(candidates) != 1:
                    errors.append("no unique clean subject with the same source training identity")
                row = {**_identity(key), "population": POPULATION, "state_identity_scope": IDENTITY_SCOPE,
                       "clean_run_label": clean.key[2],
                       "status": "excluded" if errors else "eligible", "exclusion_reasons": errors,
                       "clean_unit_errors": dict(clean.errors), "other_unit_errors": dict(other.errors),
                       "training_id": other.subject.get("training_id") if other.subject else None,
                       "training_seed": other.subject.get("training_seed") if other.subject else None,
                       "matching_basis": "campaign_and_subject_training_and_clean_reference_and_catalogue",
                       "sequence_scope": "source_defined_logical_test_index_not_wall_clock_or_all_journal_order",
                       "sequence_status": "unavailable", "clean_failure_rate_percent": None,
                       "other_failure_rate_percent": None, "other_minus_clean_failure_rate_pp": None,
                       **{name: None for name in METRIC_NAMES}}
                if not errors:
                    sequence = framework != "Indago" and not clean.sequence_errors and not other.sequence_errors
                    metrics, fractions = _metrics(clean.frequencies, other.frequencies,
                        clean.sequence if sequence else None, other.sequence if sequence else None)
                    row.update(metrics)
                    row["sequence_status"] = ("available_source_defined_logical_indexes" if sequence else
                        "unavailable_applied_indago_resume_source_not_audited" if framework == "Indago" else "unavailable_invalid_logical_indexes")
                    row["sequence_reasons"] = {"clean": dict(clean.sequence_errors), "other": dict(other.sequence_errors)}
                    row["clean_failure_rate_percent"] = 100 * sum(clean.failures.values()) / EXPECTED_BUDGET
                    row["other_failure_rate_percent"] = 100 * sum(other.failures.values()) / EXPECTED_BUDGET
                    row["other_minus_clean_failure_rate_pp"] = row["other_failure_rate_percent"] - row["clean_failure_rate_percent"]
                    boundaries.extend(_boundary_rows(_identity(key), metrics, fractions, framework))
                    c, x = set(clean.frequencies), set(other.frequencies)
                    states.append({**_identity(key), "clean_states": sorted(c), "other_states": sorted(x),
                                   "shared_states": sorted(c & x), "clean_only_states": sorted(c - x), "other_only_states": sorted(x - c)})
                    if framework == "GMBT":
                        for role in sorted(set(clean.roles) | set(other.roles)):
                            metrics, fractions = _metrics(clean.role_frequencies[role], other.role_frequencies[role])
                            role_row = {**_identity(key), "role": role, "population": "secondary_role_subset_of_all_charged_executions",
                                        "status": "eligible", "empty_role_in_one_arm": not (metrics["clean_episodes"] and metrics["other_episodes"]), **metrics}
                            roles.append(role_row)
                            boundaries.extend(_boundary_rows({**_identity(key), "role": role}, metrics, fractions, framework,
                                population="secondary_role_subset_of_all_charged_executions"))
                comparisons.append(row)
    return comparisons, boundaries, states, roles


@dataclass
class Pairs:
    rows: int = 0
    errors: Counter = field(default_factory=Counter)
    ids: set = field(default_factory=set)
    reference_ids: set = field(default_factory=set)
    valid: int = 0
    counts: dict = field(default_factory=lambda: defaultdict(Counter))
    subject_ok: bool = False
    subject_reason: str = ""
    saved_total: dict | None = None
    total_errors: Counter = field(default_factory=Counter)
    shared_reference_checked: int = 0


def _prepare_pairs(metadata, units):
    pairs = {}
    totals, duplicate_totals = {}, set()
    for row in metadata.get("matched_run_totals", []):
        key = _row_key(row)
        if key in totals:
            duplicate_totals.add(key)
        totals[key] = row
    for framework in COHORT:
        for condition in FAULTS:
            for repetition in range(1, EXPECTED_REPETITIONS + 1):
                key = framework, condition, repetition
                value = Pairs()
                value.saved_total = totals.get(key)
                if key in duplicate_totals:
                    value.total_errors["duplicate saved matched-run total"] += 1
                try:
                    subject = _subject(metadata, key, True)
                    clean = units[(framework, "clean", repetition)].subject
                    _require(clean is not None and subject["primary_q_sha256"] == subject["reference_q_sha256"] == clean["primary_q_sha256"],
                             "counterfactual subject does not identify the matched clean policy")
                    value.subject_ok = True
                except (EvidenceError, KeyError, TypeError, ValueError) as error:
                    value.subject_reason = str(error)
                pairs[key] = value
    return pairs


def _reconcile_pairs(value):
    if value.saved_total is None:
        if value.rows:
            value.total_errors["saved matched-run total unavailable"] += 1
        return
    try:
        total = value.saved_total
        _boolean(total.get("complete"))
        _require(_integer(total.get("validated_pairs")) == value.rows == value.valid,
                 "saved matched-run pair count differs from linked records")
        counts = value.counts["all_saved_linked_pairs"]
        _require(_integer(total.get("new_failing_episodes")) == counts[(False, True)], "saved new-failure total differs")
        _require(_integer(total.get("inherited_failing_episodes")) == counts[(True, True)], "saved inherited-failure total differs")
        _require(_boolean(total.get("detected_observable_internal_fault")) == (counts[(False, True)] > 0),
                 "saved matched-run discovery flag differs")
        _require(_boolean(total.get("native_alarm_claim")) is False, "saved matched-run total makes a native alarm claim")
    except (EvidenceError, KeyError, TypeError, ValueError) as error:
        value.total_errors[str(error)] += 1


def _consume_pair(row, value, unit, clean):
    value.rows += 1
    try:
        _require(value.subject_ok, "verified counterfactual subject unavailable")
        _require(row.get("framework") == "CounterfactualValidation_" + unit.key[0], "counterfactual framework identity differs")
        _require(row.get("task") == "taxi" and row.get("agent") == "dynaq", "counterfactual task identity differs")
        _require(row.get("unit") == "matched_counterfactual_episode_pair" and row.get("record_type") == "decision", "wrong counterfactual record kind")
        _require(row.get("claim") == "new_task_failure_under_matched_internal_fault_intervention", "wrong counterfactual claim")
        _require(_null(row.get("native_alarm")), "counterfactual row is not a native alarm")
        fault_id, reference_id = row.get("fault_evidence_episode_id"), row.get("reference_evidence_episode_id")
        _require(isinstance(fault_id, str) and fault_id in unit.episodes, "fault episode ID is unlinked")
        _require(isinstance(reference_id, str) and SHA.fullmatch(reference_id) is not None and reference_id != fault_id,
                 "reference episode ID is invalid")
        _require(fault_id not in value.ids and reference_id not in value.reference_ids, "duplicate counterfactual episode linkage")
        start, observed, _, labels = unit.episodes[fault_id]
        fault, reference = _boolean(row.get("fault_failure")), _boolean(row.get("reference_failure"))
        _require(fault == observed, "fault outcome disagrees with episode index")
        shared_reference_checked = clean.valid and start in clean.frequencies
        if shared_reference_checked:
            _require(reference == (clean.failures[start] > 0),
                     "saved clean replay outcome disagrees with independently observed clean outcome")
        _require(_boolean(row.get("induced_failure")) == (fault and not reference)
                 and _boolean(row.get("inherited_failure")) == (fault and reference), "counterfactual flags disagree with paired outcomes")
        _require(_boolean(row.get("same_environment_seed")), "saved same-seed assertion is absent")
        _require(_null(row.get("attack")), "unexpected attack in this common-endpoint pair")
        fault_labels, reference_labels = _nested(row.get("fault_failure_types")), _nested(row.get("reference_failure_types"))
        _require(isinstance(fault_labels, list) and tuple(sorted(set(fault_labels))) == labels, "fault symptoms disagree with episode index")
        _require(isinstance(reference_labels, list) and all(isinstance(label, str) and label for label in reference_labels)
                 and (reference or not reference_labels), "reference symptoms contradict the saved outcome")
        value.ids.add(fault_id)
        value.reference_ids.add(reference_id)
        value.valid += 1
        value.shared_reference_checked += int(shared_reference_checked)
        region = "shared_with_independent_clean_input_set" if start in clean.frequencies else "other_only_relative_to_independent_clean_input_set"
        cell = (reference, fault)
        value.counts["all_saved_linked_pairs"][cell] += 1
        value.counts[region][cell] += 1
    except (EvidenceError, KeyError, TypeError, ValueError) as error:
        value.errors[str(error)] += 1


def _pair_outputs(comparisons, units, pairs):
    summaries, cells = [], []
    for comparison in comparisons:
        key = _row_key(comparison)
        base = {**_identity(key), "scope": PAIR_SCOPE, "fresh_reference_execution_audit": False,
                "full_input_equality_independently_rechecked": False, "native_alarm_claim": False,
                "shared_reference_consistency_scope": "Boolean agreement with independently recorded clean episodes at shared semantic states only; not a fresh reference raw-episode audit",
                "expected_fault_episodes": None, "saved_pair_rows": None, "valid_linked_pairs": None,
                "pair_coverage_percent": None, "new_failure_pairs": None, "inherited_failure_pairs": None,
                "failure_removed_pairs": None, "neither_failed_pairs": None}
        if key[1] == "sham":
            base.update(status="not_applicable_no_sham_counterfactual_replays", reasons=[])
            summaries.append(base)
            continue
        value = pairs[key]
        unit = units[key]
        _reconcile_pairs(value)
        base.update(saved_pair_rows=value.rows, counterfactual_subject_verified=value.subject_ok,
                    reasons=dict(value.errors), saved_total_errors=dict(value.total_errors),
                    shared_state_reference_consistency_checked_pairs=value.shared_reference_checked,
                    shared_state_reference_consistency_failed=bool(value.errors.get(
                        "saved clean replay outcome disagrees with independently observed clean outcome")),
                    counterfactual_subject_reason=value.subject_reason)
        if comparison["status"] != "eligible":
            base["status"] = "unavailable_ineligible_matched_units"
        elif value.errors or value.total_errors:
            base["status"] = "unavailable_invalid_saved_pairs"
        elif not value.subject_ok:
            base["status"] = "unavailable_counterfactual_subject"
        elif value.valid == 0:
            base["status"] = "unavailable_no_saved_pairs"
        else:
            expected = len(unit.episodes)
            complete_validation = _boolean(value.saved_total["complete"])
            base.update(status=("incomplete_saved_validation" if not complete_validation else
                                "complete_saved_pair_coverage" if value.valid == expected else "partial_saved_pair_coverage"),
                        saved_validation_complete=complete_validation,
                        expected_fault_episodes=expected, valid_linked_pairs=value.valid,
                        pair_coverage_percent=100 * value.valid / expected,
                        new_failure_pairs=value.counts["all_saved_linked_pairs"][(False, True)],
                        inherited_failure_pairs=value.counts["all_saved_linked_pairs"][(True, True)],
                        failure_removed_pairs=value.counts["all_saved_linked_pairs"][(True, False)],
                        neither_failed_pairs=value.counts["all_saved_linked_pairs"][(False, False)])
            for region in ("all_saved_linked_pairs", "shared_with_independent_clean_input_set", "other_only_relative_to_independent_clean_input_set"):
                counts = value.counts[region]
                observed = sum(counts.values())
                clean_states = units[(key[0], "clean", key[2])].frequencies
                shared_expected = sum(count for state, count in unit.frequencies.items() if state in clean_states)
                regional_expected = expected if region == "all_saved_linked_pairs" else (
                    shared_expected if region == "shared_with_independent_clean_input_set" else expected - shared_expected)
                for reference in (False, True):
                    for fault in (False, True):
                        cells.append({**_identity(key), "region": region,
                                      "saved_clean_replay_failure": reference, "fault_episode_failure": fault,
                                      "pair_count": counts[(reference, fault)] if observed else None,
                                      "observed_pairs_in_region": observed,
                                      "expected_fault_episodes_in_region": regional_expected,
                                      "region_pair_coverage_percent": 100 * observed / regional_expected if regional_expected else None,
                                      "saved_validation_complete": complete_validation,
                                      "validation_status": base["status"],
                                      "shared_state_reference_consistency_checked_pairs": (value.shared_reference_checked
                                          if region == "all_saved_linked_pairs" else observed if region == "shared_with_independent_clean_input_set" else 0),
                                      "shared_reference_consistency_scope": base["shared_reference_consistency_scope"],
                                      "status": "observed_saved_pairs" if observed else "no_observed_pairs_in_region",
                                      "overall_pair_coverage_percent": base["pair_coverage_percent"],
                                      "scope": PAIR_SCOPE, "native_alarm_confusion_matrix": False})
        summaries.append(base)
    return summaries, cells


def _summary(comparisons, metrics=(*COUNT_METRICS, *METRIC_NAMES)):
    result = []
    groups = defaultdict(list)
    for row in comparisons:
        groups[(row["framework"], row["condition"])].append(row)
    for framework in COHORT:
        for condition in CONDITIONS[1:]:
            group = groups[(framework, condition)]
            for metric in metrics:
                values = [row[metric] for row in group if row.get("status") == "eligible" and row.get(metric) is not None]
                result.append({"framework": framework, "condition": condition, "metric": metric,
                               "unit": "count" if metric in COUNT_METRICS else "percentage_points" if metric.endswith("_pp") else "percent",
                               "n_valid_paired_repetitions": len(values), "n_planned_paired_repetitions": EXPECTED_REPETITIONS,
                               "n_unavailable": EXPECTED_REPETITIONS - len(values), "mean": fmean(values) if values else None,
                               "minimum": min(values) if values else None, "maximum": max(values) if values else None,
                               "aggregation": "unweighted_mean_of_paired_repetition_metrics",
                               "status": "complete" if len(values) == EXPECTED_REPETITIONS else "partial" if values else "unavailable"})
    return result


def _equality_summary(comparisons):
    result = []
    for framework in COHORT:
        for condition in CONDITIONS[1:]:
            group = [row for row in comparisons if row["framework"] == framework and row["condition"] == condition and row["status"] == "eligible"]
            for metric in EQUALITY_METRICS:
                values = [row[metric] for row in group if type(row.get(metric)) is bool]
                result.append({"framework": framework, "condition": condition, "equality": metric,
                    "n_equal": sum(values) if values else None, "n_different": sum(not value for value in values) if values else None,
                    "n_valid_paired_repetitions": len(values), "n_planned_paired_repetitions": EXPECTED_REPETITIONS,
                    "all_planned_repetitions_equal": all(values) if len(values) == EXPECTED_REPETITIONS else None,
                    "status": "complete" if len(values) == EXPECTED_REPETITIONS else "partial" if values else "unavailable"})
    return result


def _role_summary(roles):
    result = []
    groups = defaultdict(list)
    for row in roles:
        groups[(row["condition"], row["role"])].append(row)
    for (condition, role), rows in sorted(groups.items()):
        for metric in (*COUNT_METRICS, *METRIC_NAMES):
            values = [row[metric] for row in rows if row.get(metric) is not None]
            result.append({"framework": "GMBT", "condition": condition, "role": role, "metric": metric,
                "n_valid_paired_repetitions": len(values), "n_planned_paired_repetitions": EXPECTED_REPETITIONS,
                "mean": fmean(values) if values else None, "minimum": min(values) if values else None,
                "maximum": max(values) if values else None, "aggregation": "unweighted_mean_of_paired_role_subset_metrics",
                "unit": "count" if metric in COUNT_METRICS else "percent"})
    return result


def _unit_outputs(units):
    audit, frequencies, roles = [], [], []
    for key, unit in units.items():
        audit.append({**_identity(key), "status": "eligible" if unit.valid else "excluded", "physical_episode_rows": unit.rows,
                      "retained_validated_episode_rows": len(unit.episodes), "errors": dict(unit.errors),
                      "logical_index_errors": dict(unit.sequence_errors), "distinct_recorded_environment_seeds": len(unit.seeds),
                      "seed_in_state_identity": False, "native_subject_historical_byte_pin": False})
        for role, count in sorted(unit.roles.items()):
            roles.append({**_identity(key), "role": role, "recorded_episode_rows": count,
                          "unit_status": "eligible" if unit.valid else "excluded", "population": POPULATION})
        if unit.valid:
            for state in sorted(_reset_states()):
                frequencies.append({**_identity(key), "start_state": state, "episode_count": unit.frequencies[state],
                                    "failure_episode_count": unit.failures[state], "denominator_charged_episodes": EXPECTED_BUDGET})
    return audit, frequencies, roles


def _screen(metadata, runs):
    result = []
    for framework in metadata["config"]["frameworks"]:
        values = [row for key, row in runs.items() if key[0] == framework]
        result.append({"framework": framework, "included_in_s85_cohort": framework in COHORT,
                       "selection_basis": "predeclared_equal_budget_initial_state_search_cohort" if framework in COHORT else "separate_native_procedure_outside_this_comparison_contract",
                       "recorded_run_metric_rows_all_conditions": len(values),
                       "exclusion_based_on_observed_performance": False,
                       "does_not_imply_framework_invalid_or_unevaluated": True})
    return result


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return value


EMPTY_TABLE_FIELDS = {
    "exact_boundary_audit.csv": ("framework", "condition", "run", "population", "role", "metric", "exact_percent",
                                 "metric_numerator", "metric_denominator", "denominator_definition", "domain_saturation"),
    "state_sets_by_comparison.csv": ("framework", "condition", "run", "clean_states", "other_states", "shared_states", "clean_only_states", "other_only_states"),
    "state_frequencies_by_run.csv": ("framework", "condition", "run", "start_state", "episode_count", "failure_episode_count", "denominator_charged_episodes"),
    "role_counts.csv": ("framework", "condition", "run", "role", "recorded_episode_rows", "unit_status", "population"),
    "gmbt_role_comparison_by_run.csv": ("framework", "condition", "run", "role", "population", "status", *COUNT_METRICS, *METRIC_NAMES),
    "gmbt_role_comparison_summary.csv": ("framework", "condition", "role", "metric", "n_valid_paired_repetitions", "n_planned_paired_repetitions", "mean", "minimum", "maximum", "aggregation", "unit"),
    "saved_counterfactual_outcomes_2x2.csv": ("framework", "condition", "run", "region", "saved_clean_replay_failure", "fault_episode_failure", "pair_count", "observed_pairs_in_region", "expected_fault_episodes_in_region", "region_pair_coverage_percent", "saved_validation_complete", "validation_status", "status", "overall_pair_coverage_percent", "scope", "native_alarm_confusion_matrix"),
}


def _write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or list(EMPTY_TABLE_FIELDS.get(path.name, ()))
    _no_links(path)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(value) for key, value in row.items()})


def _tex(value):
    if value is None:
        return "N/A"
    if isinstance(value, float):
        value = f"{value:.3f}"
    mapping = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
               "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "μ": r"$\mu$"}
    return "".join(mapping.get(character, character) for character in str(value))


def _write_tex(path, summary, screen, boundary):
    lines = ["% Generated from observed saved evidence. Requires longtable and booktabs.",
             "% N/A is unavailable; it is not zero. All percentages use the stated per-run denominator.",
             r"\begin{longtable}{lllrrrr}", r"\caption{Taxi S8.5 state-projection comparisons. Equal weight per paired repetition.}\\",
             r"\toprule Framework & Condition & Metric & $n$ & Mean & Min & Max\\\midrule\endfirsthead",
             r"\toprule Framework & Condition & Metric & $n$ & Mean & Min & Max\\\midrule\endhead"]
    for row in summary:
        fields = (row["framework"], row["condition"], row["metric"], row["n_valid_paired_repetitions"], row["mean"], row["minimum"], row["maximum"])
        lines.append(" & ".join(_tex(value) for value in fields) + r"\\")
    lines += [r"\bottomrule\end{longtable}", "", "% Full per-run boundary audit and state frequencies are supplied as CSV.",
              r"\begin{longtable}{lcl}", r"\caption{Scope of the S8.5 input comparison.}\\",
              r"\toprule Framework & Included & Scope\\\midrule\endfirsthead",
              r"\toprule Framework & Included & Scope\\\midrule\endhead"]
    for row in screen:
        lines.append(" & ".join(_tex(value) for value in (row["framework"], "Yes" if row["included_in_s85_cohort"] else "No",
            "Equal-budget initial-state search" if row["included_in_s85_cohort"] else "Separate native procedure")) + r"\\")
    lines += [r"\bottomrule\end{longtable}", "", "% Exact-boundary counts are descriptive checks, not significance tests.",
              r"\begin{longtable}{llrr}", r"\caption{Counts of exact boundary values in eligible run-level metrics.}\\",
              r"\toprule Framework & Metric & Exact 0\% & Exact 100\%\\\midrule\endfirsthead",
              r"\toprule Framework & Metric & Exact 0\% & Exact 100\%\\\midrule\endhead"]
    counts = Counter((row["framework"], row["metric"], row["exact_percent"]) for row in boundary if row["population"] == POPULATION)
    for framework in COHORT:
        for metric in METRIC_NAMES:
            available = any(row["framework"] == framework and row["metric"] == metric and row["n_valid_paired_repetitions"] for row in summary)
            lines.append(" & ".join(_tex(value) for value in (framework, metric,
                counts[(framework, metric, 0)] if available else None,
                counts[(framework, metric, 100)] if available else None)) + r"\\")
    lines.append(r"\bottomrule\end{longtable}")
    _no_links(path)
    with path.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


METHODS = """# Taxi S8.5: methods and limits

The comparison covers the five predeclared initial-state-search frameworks. The
other thirteen frameworks retain their separate native procedures. Their omission
from this comparison is not based on their results.

The population is all charged common-endpoint primary-subject executions in each
run, including initialization, probes and GMBT normal-guidance preparation. It is
not a count of native-generated GMBT tests alone. Role counts and GMBT role-specific
set/frequency comparisons are separate outputs.

Clean and sham/fault runs are linked using the campaign, framework, source training
identity and seed, matched clean policy hash, and condition catalogue. Repetition
number alone is not matching evidence. A failed eligibility or identity check
excludes that complete comparison; its row remains in the planned comparison table.

An input means the semantic initial Taxi state under the verified fixed 200-step,
standard-environment, deterministic primary-policy protocol. State identity does
not include condition, policy, metadata or environment seed. This is a scoped
projection, not a new audit of the full saved execution request. Seed values are
retained in the input export. No attack or executed setup action is accepted in
the selected common-endpoint records. Requested prefix lists are absent from the
index and are not independently re-audited here. Repeated occurrences of a state
must have the same Boolean outcome under this declared deterministic protocol;
otherwise the whole unit is excluded.

For sets C and X, Jaccard is 100 |C intersection X| / |C union X|. Clean containment
and other containment use |C| and |X| respectively. Multiset overlap is 100 times
the sum of minimum occurrence counts divided by the larger episode count. For
the main equal-budget population this denominator is the common budget. Total
variation is 50 times the sum of absolute differences in normalized state
frequencies. Each statistic is computed per matched repetition, then summarized
with an unweighted mean, minimum, maximum and valid n. No episode-level independence
or significance test is asserted.

Sequence agreement uses the numeric test counter in the source-defined record key.
It requires each counter in the complete budget exactly once. CSV position is not
chronology. This is logical test-index agreement, not wall-clock or all-journal
ordering. Indago sequence results are unavailable because the applied resume
correction source is not audited by this module.

Every exact 0% or 100% run-level metric is listed with its denominator interpretation.
Complete-domain saturation is identified only when both state sets contain all
300 standard reset states. Identical sets alone do not imply equal frequencies or
sequence. Source mechanisms may be compatible with a result but do not establish
its cause or the authors' intent.

Saved counterfactual decisions are joined to the recorded faulty episodes by their
explicit IDs, after verifying the saved counterfactual subject identifies the
matched clean policy. Saved reference IDs are retained in the input export and
checked for form and uniqueness; they are not joined to reference raw episodes.
Fault outcomes and induced/inherited arithmetic are checked. For a shared state,
the saved clean-replay Boolean outcome must also agree with the independently
recorded eligible clean episodes. This does not verify a reference raw episode.
For other-only states that cross-check is unavailable. Reference
outcomes and same-input/same-seed equality remain saved assertions: reference raw
episodes are not read or replayed. The 2x2 counts are behavioral outcomes, not a
native-alarm confusion matrix. Partial coverage is reported, absent pairs are not
zero outcomes, and no sham counterfactuals are manufactured. Shared/other-only
labels refer to the independently selected clean input set, not to whether the
matched replay exists.

The separately reported clean/fault failure-rate difference compares independently
selected test sets within matched training blocks. It is descriptive and does not
isolate a policy effect from a change in tested inputs.

All calculations use the bounded saved export. No agent, framework, training,
policy or environment is executed. No original inputs are modified. The source
checks identify the frozen implementation; they do not certify every framework's
methodological fidelity or publication acceptance.
"""


def analyze(package_root):
    """Calculate S8.5 outputs without experiments; return a JSON-safe receipt."""
    root = _no_links(Path(package_root).absolute())
    _require(root.is_dir(), "Package root is missing")
    output = _no_links(root / "results")
    _require(not output.exists(), "Refusing to overwrite an existing results directory")
    extraction, extraction_read = _read_json(root / "extraction_receipt.json")
    _require(extraction.get("format") == EXTRACTION_FORMAT and extraction.get("status") == "extraction_complete"
             and extraction.get("analysis_sha256") == ANALYSIS_SHA256,
             "Completed extraction is not bound to the pinned saved Taxi analysis")
    required_paths = ("inputs/metadata.json", "inputs/selected_episodes.jsonl.gz", "inputs/matched_pairs.jsonl.gz")
    for relative in required_paths:
        pin = extraction.get("files", {}).get(relative, {})
        _require(isinstance(pin.get("sha256"), str) and SHA.fullmatch(pin["sha256"]) is not None
                 and _integer(pin.get("bytes")) > 0, "Required extracted-file pin missing: " + relative)
    metadata, metadata_receipt = _read_json(root / "inputs/metadata.json", extraction["files"]["inputs/metadata.json"])
    metadata_receipt["path"] = "inputs/metadata.json"
    runs, duplicate_runs, catalogue, duplicate_catalogue = _validate_metadata(metadata)
    units = _prepare_units(metadata, runs, duplicate_runs)
    input_receipts = [extraction_read, metadata_receipt]
    domain = _reset_states()
    print("S8.5: validating selected saved episode rows (no policy execution).", flush=True)
    for row in _jsonl(root / "inputs/selected_episodes.jsonl.gz", input_receipts,
                     metadata["index_extraction_receipts"]["episodes"], extraction["files"]["inputs/selected_episodes.jsonl.gz"]):
        key = _row_key(row)
        _require(key in units, "Unexpected episode outside the bounded five-framework condition export")
        _consume_episode(row, units[key], domain)
    _finish_units(units)
    comparisons, boundaries, state_sets, gmbt_roles = _make_comparisons(units, catalogue, duplicate_catalogue)
    pair_groups = _prepare_pairs(metadata, units)
    print("S8.5: checking explicit saved counterfactual links and outcomes.", flush=True)
    for row in _jsonl(root / "inputs/matched_pairs.jsonl.gz", input_receipts,
                     metadata["index_extraction_receipts"]["pairs"], extraction["files"]["inputs/matched_pairs.jsonl.gz"]):
        key = _row_key(row, True)
        _require(key in pair_groups, "Unexpected counterfactual outside the bounded five-framework fault export")
        _consume_pair(row, pair_groups[key], units[key], units[(key[0], "clean", key[2])])
    pair_summary, pair_cells = _pair_outputs(comparisons, units, pair_groups)
    summaries = _summary(comparisons)
    fr_summary = _summary(comparisons, ("clean_failure_rate_percent", "other_failure_rate_percent", "other_minus_clean_failure_rate_pp"))
    unit_audit, frequencies, role_counts = _unit_outputs(units)
    screen = _screen(metadata, runs)
    tables = {
        "unit_audit.csv": unit_audit, "comparison_by_run.csv": comparisons,
        "comparison_summary.csv": summaries, "equality_summary.csv": _equality_summary(comparisons),
        "exact_boundary_audit.csv": boundaries,
        "state_sets_by_comparison.csv": state_sets, "state_frequencies_by_run.csv": frequencies,
        "role_counts.csv": role_counts, "gmbt_role_comparison_by_run.csv": gmbt_roles,
        "gmbt_role_comparison_summary.csv": _role_summary(gmbt_roles),
        "saved_counterfactual_coverage_by_run.csv": pair_summary, "saved_counterfactual_outcomes_2x2.csv": pair_cells,
        "independently_selected_failure_rate_summary.csv": fr_summary, "framework_scope.csv": screen,
    }
    # Only after every input has been read and its stable read checked do we write.
    output.mkdir()
    for filename, rows in tables.items():
        _write_csv(output / filename, rows)
    _write_tex(output / "S85_Tables.tex", summaries, screen, boundaries)
    with (output / "METHODS_AND_LIMITS.md").open("x", encoding="utf-8") as stream:
        stream.write(METHODS)
    eligible = sum(row["status"] == "eligible" for row in comparisons)
    planned = len(COHORT) * (len(CONDITIONS) - 1) * EXPECTED_REPETITIONS
    _require(len(comparisons) == planned, "Internal planned-comparison coverage error")
    complete_pairs = sum(row["status"] == "complete_saved_pair_coverage" for row in pair_summary)
    partial_pairs = sum(row["status"] == "partial_saved_pair_coverage" for row in pair_summary)
    incomplete_pairs = sum(row["status"] == "incomplete_saved_validation" for row in pair_summary)
    invalid_pairs = sum(row["status"] == "unavailable_invalid_saved_pairs" for row in pair_summary)
    unavailable_pairs = sum(row["condition"] != "sham" and row["status"].startswith("unavailable") for row in pair_summary)
    main_boundaries = sum(row["population"] == POPULATION for row in boundaries)
    secondary_boundaries = len(boundaries) - main_boundaries
    observed = ("# Taxi S8.5: observed output summary\n\n"
        f"The export contains {len(units)} planned cohort units and {planned} planned clean-to-sham/fault comparisons. "
        f"{eligible} comparisons pass the eligibility and matching checks; {planned - eligible} remain excluded with reasons.\n\n"
        f"The exact-boundary audit contains {main_boundaries} main-population values and {secondary_boundaries} secondary GMBT role-subset values equal to 0% or 100%. "
        "These are exact calculations, not values rounded to a boundary. Inspect the set, frequency and sequence metrics separately.\n\n"
        f"{complete_pairs} fault comparisons have complete saved counterfactual coverage, {partial_pairs} have partial saved coverage, "
        f"{incomplete_pairs} have saved validation marked incomplete, and {unavailable_pairs} are unavailable (including {invalid_pairs} with inconsistent saved evidence). "
        "Unavailable comparisons and absent sham replays remain explicitly labelled. The saved records do not replace a fresh reference-episode audit.\n\n"
        "These checks cover recorded counts, matching and evidence availability. Framework comparisons and native-alarm accuracy require their respective analyses.\n")
    with (output / "OBSERVED_SUMMARY.md").open("x", encoding="utf-8") as stream:
        stream.write(observed)
    inventory = []
    for path in sorted(output.iterdir()):
        _no_links(path)
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        inventory.append({"filename": path.name, "sha256": hasher.hexdigest(), "size_bytes": path.stat().st_size})
    receipt = {"schema": "taxi_s85_analysis_v1", "status": "completed" if eligible == planned and not invalid_pairs else "completed_with_exclusions",
               "planned_comparisons": planned, "eligible_comparisons": eligible, "excluded_comparisons": planned - eligible,
               "planned_cohort_units": len(units), "eligible_cohort_units": sum(unit.valid for unit in units.values()),
               "exact_boundary_rows": len(boundaries), "main_population_boundary_rows": main_boundaries,
               "secondary_role_boundary_rows": secondary_boundaries, "complete_saved_counterfactual_comparisons": complete_pairs,
               "partial_saved_counterfactual_comparisons": partial_pairs, "original_inputs_modified": False,
               "incomplete_saved_validation_comparisons": incomplete_pairs, "invalid_saved_counterfactual_comparisons": invalid_pairs,
               "unavailable_saved_counterfactual_comparisons": unavailable_pairs,
               "experiments_or_policies_executed": False, "raw_journal_chronology_reconstructed": False,
               "fresh_reference_execution_audit": False, "source_evidence_scope": metadata["analysis_contract"].get("evidence_scope"),
               "input_files": input_receipts, "output_files": inventory, "output_directory": str(output)}
    with (output / "analysis_receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return receipt


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package_root", type=Path)
    print(json.dumps(analyze(parser.parse_args().package_root), indent=2, ensure_ascii=False))
