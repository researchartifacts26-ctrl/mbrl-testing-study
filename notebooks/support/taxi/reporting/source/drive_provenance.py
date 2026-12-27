"""Read-only identity/observability audit of a Taxi campaign on Drive.

Only saved JSON, GZIP JSON and non-pickle NumPy arrays are read. Production
modules are never imported and no policy, environment or training is executed.
All writes are confined to a caller-selected output directory outside inputs.
Journal checks explicitly cover the final committed receipt, not full chains.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import uuid

import numpy as np


MODEL_FIELDS = ("model_next_state", "model_reward", "model_terminated")
COMPONENT_FIELDS = ("q", *MODEL_FIELDS, "observation_counts", "planning_counts", "observed_pairs")
MAX_JSON_BYTES = 128 * 1024 * 1024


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


def array_hash(value):
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise ValueError("Object arrays are not permitted")
    return hashlib.sha256(str(array.dtype).encode() + json_bytes(list(array.shape))
                          + array.tobytes(order="C")).hexdigest()


def read_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        data = stream.read(MAX_JSON_BYTES + 1)
    if len(data) > MAX_JSON_BYTES:
        raise ValueError("JSON exceeds audit size bound")
    def invalid(value):
        raise ValueError(f"Nonfinite JSON number: {value}")
    return json.loads(data, parse_constant=invalid)


def checked_envelope(path, key):
    value = read_json(path)
    if not isinstance(value, dict) or key not in value or value.get("sha256") != digest(value[key]):
        raise ValueError(f"Invalid {key} envelope checksum")
    return value[key]


def _inside(path, parent):
    return path == parent or parent in path.parents


def _problem(problems, scope, reason, path=None, kind="mismatch"):
    item = {"scope": scope, "kind": kind, "reason": str(reason),
            "path": str(path) if path is not None else None}
    problems.append(item)
    return item


def _read(path, problems, scope):
    try:
        return read_json(path)
    except (OSError, ValueError, TypeError, EOFError) as error:
        _problem(problems, scope, error, path, "missing" if isinstance(error, FileNotFoundError) else "invalid")
        return None


def _assert(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _safe_name(value):
    _assert(isinstance(value, str) and value and Path(value).name == value
            and value not in {".", ".."}, "Unsafe path component")
    return value


def _literal_assignment(path, name):
    """Read a literal registry from verified code without importing/executing it."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing literal {name} in source")


def expected_units(config, learning_methods):
    repetitions = _integer(config["repetitions"], "repetitions")
    _assert(repetitions > 0, "At least one repetition is required")
    frameworks, conditions = config["frameworks"], config["conditions"]
    _assert(isinstance(frameworks, list) and len(frameworks) == len(set(frameworks)), "Invalid framework registry")
    _assert(isinstance(conditions, list) and len(conditions) == len(set(conditions)), "Invalid condition registry")
    for flag in ("published_baseline", "native_learning_baseline"):
        _assert(type(config[flag]) is bool, f"{flag} is not a boolean")
    result = []
    for block in range(1, repetitions + 1):
        for framework in frameworks:
            if framework in learning_methods and config["native_learning_baseline"]:
                result.append((framework, block, "native_clean"))
            elif framework not in learning_methods and config["published_baseline"]:
                result.append((framework, block, "published"))
            result.extend((framework, block, condition) for condition in conditions)
    return result


def _journal_tip(directory, identity, expected_hash=None):
    """Verify final receipt checksum/identity/completion; never claim full chain."""
    paths = sorted(Path(directory).glob("batch_*.json.gz"))
    if not paths:
        raise FileNotFoundError(f"No committed journal receipt: {directory}")
    payload = checked_envelope(paths[-1], "payload")
    _assert(payload.get("schema_version") == 1, "Unsupported journal schema")
    _assert(payload.get("identity") == identity, "Journal tip identity mismatch")
    _assert(payload.get("complete") is True, "Journal tip is not complete")
    actual = digest(payload)
    if expected_hash is not None:
        _assert(actual == expected_hash, "Journal tip does not match saved evidence hash")
    index = _integer(payload.get("batch_index"), "batch_index")
    _assert(paths[-1].name == f"batch_{index:05d}_{actual[:16]}.json.gz", "Journal tip filename/hash mismatch")
    _assert(len(paths) == index + 1, "Journal batch count does not match final index")
    starts = [_integer(payload.get(k), k) for k in ("start_index", "end_index")]
    events = payload.get("events")
    _assert(isinstance(events, list) and starts[1] - starts[0] == len(events), "Journal tip event boundary mismatch")
    for offset, event in enumerate(events):
        _assert(event.get("execution_index") == starts[0] + offset, "Journal tip noncontiguous event index")
    return payload


def _training(entry, allowed_root):
    directory = Path(entry["directory"]).resolve()
    _assert(_inside(directory, allowed_root), "Training path is outside the declared project/campaign tree")
    state = checked_envelope(directory / "checkpoint.json.gz", "state")
    definition = read_json(directory / "definition.json")
    _assert(digest(definition) == entry.get("training_id"), "Training definition hash mismatch")
    _assert(definition.get("seed") == entry.get("seed") == state.get("seed"), "Training seed mismatch")
    _assert(digest(state) == entry.get("state_sha256"), "Indexed training-state hash mismatch")
    q = np.asarray(state["q"], dtype=np.float32)
    _assert(q.ndim == 2 and np.isfinite(q).all(), "Invalid training Q-table")
    _assert(array_hash(q) == entry.get("q_sha256"), "Indexed training Q hash mismatch")
    exported = np.load(directory / "q.npy", allow_pickle=False)
    _assert(array_hash(exported) == entry.get("q_sha256"), "Training q.npy hash mismatch")
    tip = _journal_tip(directory / "journal", {"training_id": entry["training_id"],
                       "seed": entry["seed"], "definition": definition})
    _assert(digest(tip.get("method_state")) == entry["state_sha256"], "Training export differs from completed journal tip")
    return state


def _component_hashes(state):
    return {field: digest(state[field]) for field in COMPONENT_FIELDS}


def _census(campaign_root, fingerprint, q, expected_states, expected_rows, cache):
    q_hash = array_hash(q)
    if q_hash not in cache:
        path = campaign_root / "reference" / q_hash / "census.json"
        payload = checked_envelope(path, "payload")
        _assert(payload.get("q_sha256") == q_hash, "Reference census belongs to a different Q-table")
        rows = payload.get("states")
        _assert(isinstance(rows, dict), "Reference census states missing")
        _assert(set(rows) == {str(s) for s in expected_states}, "Reference census domain mismatch")
        for key, row in rows.items():
            _assert(row.get("state") == int(key) and type(row.get("failure")) is bool,
                    "Invalid reference census state/failure label")
        _journal_tip(path.parent / "records", {"fingerprint": fingerprint, "framework": "ReferenceCensus",
                     "run": 0, "condition": q_hash}, expected_hash=payload.get("evidence_hash"))
        _assert(isinstance(payload.get("evidence_hash"), str), "Reference census has no evidence hash")
        cache[q_hash] = rows
    _assert(cache[q_hash] == expected_rows, "Condition-embedded census differs from the verified census receipt")
    return cache[q_hash]


def _classify(row):
    if row.get("saved_evidence_identity_verified") is not True:
        return "unresolved_evidence"
    if row["condition"] in {"clean", "sham"}:
        return "control"
    if row.get("activated_planning_updates") is None:
        return "activation_unknown"
    if row["activated_planning_updates"] == 0:
        return "not_activated"
    if row.get("local_target_effect_updates") is None:
        return "local_effect_unknown"
    if row["local_target_effect_updates"] == 0:
        return "activated_without_local_target_effect"
    if row.get("induced_failing_reset_state_count") is None:
        return "task_observability_unknown"
    if row["induced_failing_reset_state_count"] > 0:
        return "verified_new_task_failure_on_reset_census"
    if row.get("changed_greedy_states") is None:
        return "policy_effect_unknown"
    return "changed_policy_without_new_reset_failure" if row["changed_greedy_states"] > 0 else "local_effect_without_greedy_policy_change"


def _write_json(path, value):
    data = json_bytes(value)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("xb") as stream:
        stream.write(data)
    temporary.replace(path)


def _write_csv(path, rows, fallback):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or fallback
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
    temporary.replace(path)


def run(campaign_root: Path, frozen_source_dir: Path, output_dir: Path) -> dict:
    """Audit saved Drive evidence; preserve missing values as null/empty cells."""
    campaign_root, frozen_source_dir, output_dir = map(lambda p: Path(p).resolve(),
                                                      (campaign_root, frozen_source_dir, output_dir))
    for protected in (campaign_root, frozen_source_dir):
        if _inside(output_dir, protected) or _inside(protected, output_dir):
            raise ValueError("Output directory must be separate from campaign and frozen source inputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    problems, source_rows, fault_rows, training_rows = [], [], [], []
    summary = {"schema_version": 1, "scope": "saved_evidence_identity_and_observability",
               "campaign_root": str(campaign_root), "frozen_source_dir": str(frozen_source_dir),
               "original_inputs_modified": False, "production_modules_imported": False,
               "dynamic_reference_recomputed": False, "full_journal_chains_reverified": False,
               "journal_scope": "final committed checksum/identity/completion receipts only",
               "campaign_manifest_fingerprint_verified": None,
               "source_files_expected": None, "source_files_verified": None,
               "expected_unit_count_from_config": None, "expected_unit_plan_verified": None,
               "training_blocks_expected": None, "training_index_coverage_verified": None,
               "condition_blocks_expected": None,
               "limitations": ["An expected-unit plan is not an execution-completion ledger.",
                               "A standard-reset fault census is not a framework detection result.",
                               "Source hashes establish campaign identity, not paper-method fidelity.",
                               "Saved reference receipts are checked, not independently rerun.",
                               "Null/blank values mean unknown, missing or unresolved, never zero."]}
    manifest = _read(campaign_root / "manifest.json", problems, "campaign_manifest")
    config, definition = None, None
    if isinstance(manifest, dict):
        try:
            definition = manifest["definition"]
            _assert(isinstance(definition, dict), "Manifest definition is not an object")
            summary["campaign_manifest_fingerprint_verified"] = digest(definition) == manifest.get("fingerprint")
            _assert(summary["campaign_manifest_fingerprint_verified"], "Canonical campaign fingerprint mismatch")
            config = definition["config"]
            _assert(isinstance(config, dict), "Manifest config is not an object")
            summary["study_id"] = config.get("study_id")
            sources = definition["sources"]
            _assert(isinstance(sources, dict) and sources, "Manifest has no source hashes")
            summary["source_files_expected"] = len(sources)
            for name, expected in sources.items():
                scope = "source:" + str(name)
                row = {"file": name, "expected_sha256": expected, "actual_sha256": None,
                       "verified": None, "reason": None}
                try:
                    path = frozen_source_dir / _safe_name(name)
                    row["actual_sha256"] = file_hash(path)
                    row["verified"] = row["actual_sha256"] == expected
                    _assert(row["verified"], "Frozen source hash mismatch")
                except (OSError, ValueError) as error:
                    row["reason"] = str(error)
                    _problem(problems, scope, error, locals().get("path"), "missing" if isinstance(error, FileNotFoundError) else "mismatch")
                source_rows.append(row)
            summary["source_files_verified"] = sum(r["verified"] is True for r in source_rows)
            summary["source_fingerprint_verified"] = config.get("source_fingerprint") == digest(sources)
            if not summary["source_fingerprint_verified"]:
                _problem(problems, "source_registry", "Config source_fingerprint differs from source map")
        except (KeyError, TypeError, ValueError) as error:
            _problem(problems, "campaign_manifest", error, campaign_root / "manifest.json")
            config = None
    if config is not None:
        try:
            n = _integer(config["repetitions"], "repetitions")
            _assert(n > 0, "At least one repetition is required")
            conditions = config["conditions"]
            _assert(isinstance(conditions, list) and len(conditions) == len(set(conditions)) and "clean" in conditions,
                    "Invalid or missing clean condition")
            for condition in conditions:
                _safe_name(condition)
            summary["training_blocks_expected"] = n
            summary["condition_blocks_expected"] = n * len(conditions)
            verified_source = {r["file"] for r in source_rows if r["verified"] is True}
            _assert("campaign.py" in verified_source, "Unit derivation requires verified campaign.py")
            learning_methods = _literal_assignment(frozen_source_dir / "campaign.py", "LEARNING_METHODS")
            wanted = Counter(expected_units(config, learning_methods))
            summary["expected_unit_count_from_config"] = sum(wanted.values())
            saved_plan = _read(campaign_root / "expected_units.json", problems, "expected_unit_plan")
            if saved_plan is not None:
                actual = Counter((r["framework"], r["run"], r["condition"]) for r in saved_plan)
                summary["expected_unit_plan_verified"] = actual == wanted
                summary["expected_unit_plan_missing"] = [list(k) + [v] for k, v in (wanted - actual).items()]
                summary["expected_unit_plan_extra"] = [list(k) + [v] for k, v in (actual - wanted).items()]
                if actual != wanted:
                    _problem(problems, "expected_unit_plan", "Saved plan differs from config-derived framework/block/condition units")
        except (KeyError, TypeError, ValueError, OSError, SyntaxError) as error:
            _problem(problems, "configuration", error)
            config = None
    if config is not None:
        # Standard campaign layout: project/results/taxi/dynaq/study_id.
        project_root = campaign_root.parents[3] if len(campaign_root.parents) >= 4 and campaign_root.parents[2].name == "results" else campaign_root
        index = _read(campaign_root / "training_index.json", problems, "training_index")
        entries = {}
        if isinstance(index, list):
            try:
                counts = Counter(_integer(e["run"], "training run") for e in index)
                summary["training_index_coverage_verified"] = counts == Counter(range(1, n + 1))
                if not summary["training_index_coverage_verified"]:
                    _problem(problems, "training_index", "Missing, duplicate or unexpected training block IDs")
                entries = {e["run"]: e for e in index if counts[e["run"]] == 1 and e["run"] in range(1, n + 1)}
            except (KeyError, TypeError, ValueError) as error:
                _problem(problems, "training_index", error)
        elif index is not None:
            _problem(problems, "training_index", "Training index is not a list")
        resets = definition.get("specification", {}).get("reset_states")
        reachable = definition.get("specification", {}).get("reachable_nonterminal_states")
        census_cache = {}
        for block in range(1, n + 1):
            source_state, model_receipt_verified = None, None
            entry = entries.get(block)
            tr = {"block": block, "training_id": entry.get("training_id") if entry else None,
                  "checkpoint_identity_verified": None, "model_reference_receipt_verified": None, "reason": None}
            try:
                _assert(entry is not None, "Training block is missing or duplicated in index")
                source_state = _training(entry, project_root)
                _assert(source_state.get("completed_episodes") == config["training_episodes"], "Training episode count differs from config")
                tr["checkpoint_identity_verified"] = True
            except (OSError, KeyError, TypeError, ValueError, EOFError) as error:
                tr["reason"] = str(error)
                _problem(problems, f"training:block_{block:02d}", error)
                source_state = None
            base = campaign_root / "conditions" / f"block_{block:02d}"
            validation = _read(base / "observed_model_validation.json", problems, f"model_reference:block_{block:02d}")
            if validation is not None and source_state is not None:
                try:
                    _assert(validation.get("source_model_hashes") == {k: digest(source_state[k]) for k in MODEL_FIELDS}, "Model reference receipt source hashes mismatch")
                    _assert(validation.get("observed_entries_checked") == len(source_state["observed_pairs"]), "Model reference receipt count mismatch")
                    _assert(validation.get("consistent") is True and validation.get("mismatches") == [], "Saved observed model reference reports inconsistency")
                    _assert(validation.get("learned_entries_filled_or_repaired") == 0, "Reference receipt does not establish no model filling/repair")
                    model_receipt_verified = True
                except (KeyError, TypeError, ValueError) as error:
                    model_receipt_verified = False
                    _problem(problems, f"model_reference:block_{block:02d}", error)
            tr["model_reference_receipt_verified"] = model_receipt_verified
            training_rows.append(tr)
            clean_state = None
            try:
                clean_state = checked_envelope(base / "clean/state.json.gz", "state")
            except (OSError, KeyError, TypeError, ValueError, EOFError) as error:
                _problem(problems, f"clean_state:block_{block:02d}", error)
            for condition in conditions:
                directory = base / condition
                scope = f"condition:block_{block:02d}/{condition}"
                row = {"block": block, "condition": condition, "fault_instance_id": f"block_{block:02d}/{condition}",
                       "state_sha256_verified": None, "saved_evidence_identity_verified": None,
                       "model_reference_receipt_verified": model_receipt_verified,
                       "planning_tip_verified": None, "census_receipts_verified": None,
                       "changed_component_entries": None, "activated_planning_updates": None,
                       "local_target_effect_updates": None, "local_float32_update_effect_updates": None,
                       "max_abs_local_target_difference": None, "q_changed_from_clean": None,
                       "max_abs_q_difference": None, "changed_greedy_states": None,
                       "induced_failing_reset_state_count": None, "observable_task_fault_census": None,
                       "classification": "unresolved_evidence", "reasons": []}
                evidence = _read(directory / "evidence.json", problems, scope)
                try:
                    state = checked_envelope(directory / "state.json.gz", "state")
                    row["state_sha256_verified"] = True
                    _assert(isinstance(evidence, dict), "Condition evidence missing or invalid")
                    _assert(evidence.get("run") == block and evidence.get("condition") == condition
                            and evidence.get("fault_instance_id") == row["fault_instance_id"], "Condition/block/fault ID mismatch")
                    _assert(entry is not None and evidence.get("training_id") == entry.get("training_id"), "Condition training ID mismatch")
                    _assert(Path(evidence["state_path"]).resolve() == directory / "state.json.gz", "Condition declared state_path mismatch")
                    _assert(Path(evidence["reference_state_path"]).resolve() == base / "clean/state.json.gz", "Condition clean-reference path mismatch")
                    _assert(evidence.get("final_component_hashes") == _component_hashes(state), "Final component hash mismatch")
                    _assert(source_state is not None and clean_state is not None, "Verified source or clean checkpoint unavailable")
                    _assert(evidence.get("source_component_hashes") == _component_hashes(source_state), "Condition source component hash mismatch")
                    injection = evidence["injection"]
                    _assert(injection.get("operator") == condition, "Injection operator mismatch")
                    changed = json.loads(json_bytes(source_state))
                    site = injection.get("site")
                    if site is not None:
                        s, a = site["state"], site["action"]
                        _assert(site["pair"] == s * len(source_state["q"][s]) + a, "Injection site encoding mismatch")
                        _assert(changed[injection["field"]][s][a] == injection["before"], "Injection before-value mismatch")
                        changed[injection["field"]][s][a] = injection["after"]
                    _assert(evidence.get("changed_component_hashes") == _component_hashes(changed), "Injected component hash mismatch")
                    row["changed_component_entries"] = _integer(injection.get("changed_component_entries"), "changed_component_entries")
                    actual_changes = sum(int(np.count_nonzero(np.asarray(source_state[k]) != np.asarray(changed[k])))
                                         for k in COMPONENT_FIELDS if k != "observed_pairs")
                    _assert(actual_changes == row["changed_component_entries"], "Injected entry count differs from source/checkpoint values")
                    if condition in {"clean", "sham"}:
                        _assert(actual_changes == 0 and site is None and injection.get("field") is None, "Control injection is not an identity")
                    elif condition == "planner_successor_min":
                        _assert(site is None and actual_changes == 0 and injection.get("field") == "planner_successor_reduction"
                                and injection.get("before") == "max" and injection.get("after") == "min", "Planner intervention identity mismatch")
                    else:
                        fields = {"model_transition_repeat": "model_next_state", "model_reward_sign": "model_reward",
                                  "model_premature_terminal": "model_terminated", "model_missed_terminal": "model_terminated"}
                        _assert(condition in fields and site is not None and actual_changes == 1
                                and injection.get("field") == fields[condition], "Model intervention identity mismatch")
                        _assert(site["pair"] in source_state["observed_pairs"], "Injection site was not observed in the trained model")
                        expected_after = (site["state"] if condition == "model_transition_repeat" else
                                          -float(injection["before"]) if condition == "model_reward_sign" else
                                          condition == "model_premature_terminal")
                        _assert(injection["after"] == expected_after, "Model intervention value does not implement declared operator")
                    for field in (*MODEL_FIELDS, "observation_counts", "observed_pairs"):
                        _assert(state[field] == changed[field], f"Planning unexpectedly changed {field}")
                    q64, clean64 = np.asarray(state["q"], dtype=float), np.asarray(clean_state["q"], dtype=float)
                    _assert(q64.ndim == 2 and q64.shape == clean64.shape and np.isfinite(q64).all() and np.isfinite(clean64).all(), "Invalid or mismatched Q tables")
                    delta = q64 - clean64
                    derived = {"q_changed_from_clean": bool(np.any(delta)), "max_abs_q_difference": float(np.max(np.abs(delta))),
                               "changed_greedy_states": int(np.count_nonzero(np.argmax(q64, axis=1) != np.argmax(clean64, axis=1)))}
                    for key, value in derived.items():
                        _assert(type(evidence.get(key)) is type(value) and evidence[key] == value, f"Saved {key} disagrees with checked Q tables")
                        row[key] = value
                    if condition == "sham":
                        _assert(not derived["q_changed_from_clean"], "Sham control changed Q")
                    activation = evidence["activation"]
                    schedule = read_json(base / "planning_schedule.json")
                    _assert(isinstance(schedule, list) and len(schedule) == evidence.get("planning_updates"), "Planning schedule length mismatch")
                    tip = _journal_tip(directory / "planning", {"preparation_fingerprint": manifest["fingerprint"],
                                       "condition_id": condition, "record_unit": "planning_backup"})
                    method_state = tip["method_state"]
                    _assert(tip["end_index"] == len(schedule) == method_state.get("completed_updates"), "Planning completion count mismatch")
                    _assert(method_state.get("counts") == activation, "Planning receipt counters differ from condition evidence")
                    _assert(method_state.get("q") == state["q"], "Planning receipt final Q differs from condition state")
                    row["planning_tip_verified"] = True
                    for out, field in (("activated_planning_updates", "activated_updates"),
                                       ("local_target_effect_updates", "local_target_effect_updates"),
                                       ("local_float32_update_effect_updates", "local_float32_update_effect_updates")):
                        row[out] = _integer(activation.get(field), field)
                    n_actions = len(source_state["q"][0])
                    _assert(all(type(pair) is int and pair in source_state["observed_pairs"] for pair in schedule),
                            "Planning schedule contains an unobserved/invalid pair")
                    expected_activations = (sum(not changed["model_terminated"][pair // n_actions][pair % n_actions] for pair in schedule)
                                            if condition == "planner_successor_min" else
                                            sum(pair == site["pair"] for pair in schedule) if site is not None else 0)
                    _assert(row["activated_planning_updates"] == expected_activations, "Activation count disagrees with recorded schedule and injection site")
                    effect = activation.get("max_abs_local_target_difference")
                    _assert(isinstance(effect, (int, float)) and not isinstance(effect, bool) and math.isfinite(effect) and effect >= 0,
                            "Invalid local target difference")
                    row["max_abs_local_target_difference"] = effect
                    _assert(row["local_float32_update_effect_updates"] <= row["local_target_effect_updates"] <= row["activated_planning_updates"] <= len(schedule),
                            "Activation/effect counters are inconsistent")
                    _assert(isinstance(resets, list) and isinstance(reachable, list), "Reset/reachable domains missing from manifest")
                    subject = _census(campaign_root, manifest["fingerprint"], q64.astype(np.float32), reachable,
                                      evidence["subject_census"], census_cache)
                    reference = _census(campaign_root, manifest["fingerprint"], clean64.astype(np.float32), reachable,
                                        evidence["reference_census"], census_cache)
                    _assert(set(resets) <= set(reachable), "Reset domain not contained in reachable domain")
                    induced = [s for s in resets if subject[str(s)]["failure"] and not reference[str(s)]["failure"]]
                    inherited = [s for s in resets if subject[str(s)]["failure"] and reference[str(s)]["failure"]]
                    _assert(evidence.get("induced_failing_reset_states") == induced, "Induced-failure census list mismatch")
                    _assert(evidence.get("inherited_failing_reset_states") == inherited, "Inherited-failure census list mismatch")
                    _assert(type(evidence.get("observable_task_fault")) is bool and evidence["observable_task_fault"] == bool(induced), "Saved observability flag mismatch")
                    row["census_receipts_verified"] = True
                    row["induced_failing_reset_state_count"] = len(induced)
                    row["observable_task_fault_census"] = bool(induced)
                    _assert(model_receipt_verified is True, "Observed-model source-reference receipt unresolved")
                    row["saved_evidence_identity_verified"] = True
                except (OSError, KeyError, IndexError, TypeError, ValueError, EOFError) as error:
                    row["reasons"].append(str(error))
                    _problem(problems, scope, error, directory)
                row["classification"] = _classify(row)
                fault_rows.append(row)
    aggregate = []
    for condition in dict.fromkeys(r["condition"] for r in fault_rows):
        rows = [r for r in fault_rows if r["condition"] == condition]
        verified = [r for r in rows if r["saved_evidence_identity_verified"] is True]
        aggregate.append({"condition": condition, "blocks_expected": summary["training_blocks_expected"],
                          "blocks_with_verified_saved_identity": len(verified),
                          "blocks_unresolved": len(rows) - len(verified),
                          "activated_blocks_among_verified": sum(r["activated_planning_updates"] > 0 for r in verified) if verified else None,
                          "local_target_effect_blocks_among_verified": sum(r["local_target_effect_updates"] > 0 for r in verified) if verified else None,
                          "greedy_policy_change_blocks_among_verified": sum(r["changed_greedy_states"] > 0 for r in verified) if verified else None,
                          "new_reset_failure_blocks_among_verified": sum(r["induced_failing_reset_state_count"] > 0 for r in verified) if verified else None,
                          "classification_counts": dict(Counter(r["classification"] for r in rows)),
                          "denominator_note": "Observable counts use verified blocks only; unresolved blocks are not zeros."})
    summary["condition_blocks_with_verified_saved_identity"] = sum(r["saved_evidence_identity_verified"] is True for r in fault_rows)
    summary["training_blocks_with_verified_checkpoint_identity"] = sum(r["checkpoint_identity_verified"] is True for r in training_rows)
    summary["model_reference_receipts_verified"] = sum(r["model_reference_receipt_verified"] is True for r in training_rows)
    summary["status"] = "verified_saved_evidence" if not problems and config is not None else "unresolved"
    summary["problems"] = problems
    summary["training_blocks"] = training_rows
    summary["outputs"] = ["provenance_summary.json", "source_identity.csv", "fault_observability_by_block.csv", "fault_observability_summary.csv"]
    _write_csv(output_dir / "source_identity.csv", source_rows, ["file", "expected_sha256", "actual_sha256", "verified", "reason"])
    _write_csv(output_dir / "fault_observability_by_block.csv", fault_rows, ["block", "condition", "classification", "reasons"])
    _write_csv(output_dir / "fault_observability_summary.csv", aggregate, ["condition", "blocks_expected", "blocks_unresolved"])
    _write_json(output_dir / "provenance_summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.campaign_root, args.source_dir, args.output_dir)
    print(json.dumps({"status": report["status"], "problems": len(report["problems"]),
                      "output_dir": str(args.output_dir)}, indent=2))
