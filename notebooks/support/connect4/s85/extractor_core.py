"""Read-only extraction of saved STARLA-v2 Connect Four input payloads.

This module uses only Python's standard library. It never imports an experiment
package, executes a model, mounts Drive, scans campaign directories recursively,
loads checkpoint states, or reads reusable asset directories. It verifies the
pinned completed journal indices and streams their JSON event chunks. Only a
new local export directory is written; optional copying creates a new folder.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import uuid
from zipfile import ZIP_DEFLATED, ZipFile

PINNED_CONTRACT = None  # Filled mechanically in the standalone release.
MAX_METADATA_BYTES = 8 * 1024 * 1024
MAX_CHUNK_BYTES = 64 * 1024 * 1024
MAX_DECOMPRESSED_BYTES = 256 * 1024 * 1024
HEX64 = re.compile(r"^[0-9a-f]{64}$")
CHUNK_NAME = re.compile(r"^chunks/[0-9]{6}-[0-9a-f]{16}\.json\.gz$")
CONDITIONS = ("clean", "sham", "dynamics_action_shift", "reward_sign", "backup_player_sign")


class EvidenceMismatch(RuntimeError):
    """A saved byte, identity, payload, or completed cohort did not verify."""


def require(value, message):
    if not value:
        raise EvidenceMismatch(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def fingerprint(value):
    return sha256(canonical(value))


def strict_json(raw):
    def unique(pairs):
        out = {}
        for key, value in pairs:
            require(key not in out, "Duplicate JSON key: " + key)
            out[key] = value
        return out
    def bad_constant(value):
        raise EvidenceMismatch("Nonfinite JSON constant: " + value)
    return json.loads(raw, object_pairs_hook=unique, parse_constant=bad_constant)


def read_bytes(path, maximum):
    with Path(path).open("rb") as stream:
        raw = stream.read(maximum + 1)
    require(len(raw) <= maximum, "Input exceeds bounded read size: " + str(path))
    return raw


def digest(value, label):
    require(isinstance(value, str) and HEX64.fullmatch(value), "Invalid digest: " + label)
    return value


def integer(value, label, minimum=0):
    require(type(value) is int and value >= minimum, "Invalid integer: " + label)
    return value


def write_new_json(path, value):
    with Path(path).open("xb") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                                allow_nan=False).encode("utf-8"))


def setup_from_prefix(prefix):
    """Replay only a stored setup using independent Connect Four rules.

    This is a deterministic data-validation operation, not policy execution.
    No new input is generated and no game beyond the saved setup is played.
    """
    require(isinstance(prefix, list) and len(prefix) <= 20, "Invalid/out-of-domain setup prefix")
    grid, player = [[0] * 7 for _ in range(6)], 1
    for position, action in enumerate(prefix):
        require(type(action) is int and 0 <= action < 7, "Noninteger/illegal setup action")
        require(grid[0][action] == 0, "Setup drops into a full column")
        row = next(r for r in range(5, -1, -1) if grid[r][action] == 0)
        grid[row][action] = player
        for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
            for start in range(-3, 1):
                cells = [(row + (start + k) * dr, action + (start + k) * dc) for k in range(4)]
                if all(0 <= r < 6 and 0 <= c < 7 and grid[r][c] == player for r, c in cells):
                    raise EvidenceMismatch("Terminal win in stored setup at move " + str(position + 1))
        require(any(x == 0 for x in grid[0]), "Terminal full-board setup")
        player = -player
    flat = [value for row in grid for value in row]
    case_id = "case_" + fingerprint({"board": flat, "to_play": player})
    return grid, flat, player, case_id


def validate_contract(contract):
    require(contract["schema"] == "connect4_starla_v2_input_extraction_contract_v1", "Wrong extraction contract")
    jobs = contract["jobs"]
    require(len(jobs) == 50, "Production contract must cover the exact 50 STARLA-v2 jobs")
    require(len({j["job_id"] for j in jobs}) == 50, "Duplicate expected job")
    require({(j["condition"], j["tester_rep"]) for j in jobs} ==
            {(c, r) for c in CONDITIONS for r in range(1, 11)}, "Incomplete condition/repetition grid")
    for job in jobs:
        for field in ("job_id", "definition_sha256", "index_sha256", "last_commit"):
            digest(job[field], field)
        expected = int(fingerprint([contract["master_seed"], "STARLA", job["condition"],
                                    job["tester_rep"]])[:16], 16) % (2**32 - 1)
        require(job["seed"] == expected, "Job seed disagrees with saved producer contract")
        require(job["expected_primary_executions"] == 500, "Wrong primary execution cap")


def select_completed_index(job_root, job, contract):
    """Use only byte-pinned current or previous index; no scan, merge, or repair."""
    failures = []
    for basename in ("index.json", "index.previous.json"):
        path = job_root / basename
        try:
            raw = read_bytes(path, MAX_METADATA_BYTES)
        except FileNotFoundError:
            failures.append(basename + ": absent")
            continue
        # Permission and I/O errors deliberately propagate. No mount or remount.
        if sha256(raw) != job["index_sha256"]:
            failures.append(basename + ": does not match pinned completed bytes")
            continue
        index = strict_json(raw)
        require(index.get("schema") == contract["schema_version"], "Journal schema mismatch")
        require(index.get("identity") == job["job_id"], "Foreign journal index")
        require(index.get("complete") is True and index.get("status") == "complete", "Pinned journal is not complete")
        commits = index.get("commits")
        require(isinstance(commits, list) and len(commits) == job["expected_commits"], "Pinned commit count changed")
        require(bool(commits) and commits[-1].get("commit_id") == job["last_commit"], "Last completed commit differs from saved review")
        parent = None
        for number, commit in enumerate(commits):
            require(commit.get("number") == number and commit.get("parent") == parent, "Broken immutable commit chain")
            require(fingerprint({k: v for k, v in commit.items() if k != "commit_id"}) == commit.get("commit_id"), "Commit body digest mismatch")
            rel = commit.get("events_path", "")
            require(isinstance(rel, str) and CHUNK_NAME.fullmatch(rel), "Unsafe/nonstandard event path")
            require(rel == f"chunks/{number:06d}-{digest(commit['events_sha256'], 'event chunk')[:16]}.json.gz", "Chunk path disagrees with commit identity")
            integer(commit.get("event_count"), "event count")
            parent = commit["commit_id"]
        require(commits[-1].get("complete") is True and commits[-1].get("status") == "complete", "Final commit is not completed")
        return path, raw, index
    raise EvidenceMismatch("No unchanged pinned completed index for " + job["job_id"] + "; " + "; ".join(failures))


def checked_verdict(verdict):
    require(isinstance(verdict, dict), "Missing independent verdict")
    require(verdict.get("trace_valid") is True and verdict.get("complete_game") is True, "Common execution verdict is invalid/incomplete")
    require(verdict.get("errors") == [], "Independent verdict has trace errors")
    names = ("verified_failure", "task_loss", "illegal_action", "draw", "win")
    require(all(type(verdict.get(k)) is bool for k in names), "Missing/nonboolean common verdict")
    require(verdict["verified_failure"] == (verdict["task_loss"] or verdict["illegal_action"]), "Common failure is not loss-or-illegal")
    labels = verdict.get("labels")
    require(isinstance(labels, list) and all(isinstance(x, str) for x in labels), "Missing failure labels")
    return {**{key: verdict[key] for key in names}, "labels": sorted(set(labels)),
            "trace_valid": True, "complete_game": True, "oracle_id": verdict.get("oracle_id")}


def check_event_envelope(event, event_number, job, contract):
    require(isinstance(event, dict), "Event is not a JSON object")
    require(event.get("event_index") == event_number, "Event order is not the complete journal order")
    require(event.get("event_id") == fingerprint([job["job_id"], event_number]), "Event identity mismatch")
    expected = {"framework": "STARLA", "condition": job["condition"], "tester_rep": job["tester_rep"],
                "study_id": contract["study_id"], "subject_id": contract["subject_id"],
                "controller_id": contract["controller_id"], "config_id": contract["config_id"],
                "framework_source_id": contract["source_id"], "schema_version": contract["schema_version"]}
    for key, value in expected.items():
        require(event.get(key) == value, "Event envelope mismatch: " + key)


def primary_row(event, job, contract, source):
    result = event.get("result")
    require(isinstance(result, dict), "Missing primary result payload")
    require(event.get("endpoint") == result.get("endpoint") == "full_game", "Not a full-game input")
    require(event.get("policy_origin") == "primary_subject" and event.get("training_instance_id") is None, "Unexpected derived policy")
    require(event.get("effective_condition") == job["condition"], "Effective condition differs")
    require(result.get("subject_id") == contract["subject_id"] and result.get("controller_id") == contract["controller_id"], "Result subject/controller mismatch")
    prefix = result.get("setup_prefix")
    require(event.get("setup_prefix") == prefix, "Event/result setup prefix differs")
    grid, flat, side, case_id = setup_from_prefix(prefix)
    require(result.get("initial_board") == grid, "Board does not equal replayed saved prefix")
    require(result.get("side_to_play") == side and result.get("tested_player") == side, "Wrong side-to-play/tested player")
    require(event.get("case_id") == result.get("case_id") == case_id, "Stored case ID does not match canonical board/player")
    history_id = "history_" + fingerprint(prefix)
    require(result.get("history_id") == history_id, "Stored setup-history identity differs")
    seed = integer(result.get("seed"), "execution seed")
    require(event.get("seed") == seed == job["seed"], "Actual execution seed differs from expected STARLA job seed")
    require(result.get("opponent") == contract["opponent"], "Opponent protocol changed")
    require(result.get("opponent_rng_key") is None and result.get("opponent_rng_spec") is None, "Unexpected opponent RNG override")
    require(result.get("environment_config") == {} and result.get("reference_script") is False
            and result.get("auxiliary_behavior_epsilon") == 0.0, "Altered execution semantics in common cohort")
    execution_spec = {"case": case_id, "controller": contract["controller_id"], "condition": job["condition"],
                      "seed": seed, "opponent": contract["opponent"], "endpoint": "full_game", "attack": None,
                      "environment": {}, "opponent_seed": seed, "opponent_turn_offset": 0, "tested_player": side,
                      "opponent_rng_key": None, "action_script": [], "opponent_action_script": [], "behavior_epsilon": 0.0}
    execution_id = "execution_" + fingerprint(execution_spec)
    require(event.get("execution_identity") == result.get("execution_identity") == execution_id, "Execution hash contradicts declared semantic contract")
    verdict = checked_verdict(event.get("independent_validation"))
    require(verdict["oracle_id"] == contract["oracle_id"], "Unexpected common oracle")
    for rk, vk in (("task_failure", "verified_failure"), ("loss", "task_loss"),
                   ("illegal_action", "illegal_action"), ("draw", "draw"), ("win", "win")):
        require(type(result.get(rk)) is bool and result[rk] == verdict[vk], "Result/verdict disagreement: " + rk)
    require(result.get("process_error") is None and result.get("truncated") is False, "Process/truncation error")
    return {"configuration": "muzero_connect4", "cohort": "STARLA_selector_v2", "framework": "STARLA",
            "condition": job["condition"], "tester_rep": job["tester_rep"], "job_id": job["job_id"],
            "event_id": event["event_id"], "event_index": event["event_index"],
            "charged_index": integer(event.get("charged_index"), "charged index", 1),
            "case_id": case_id, "initial_board": flat, "side_to_play": side,
            "setup_prefix": prefix, "history_id": history_id, "execution_identity": execution_id,
            "seed": seed, "opponent": result["opponent"], "endpoint": result["endpoint"], "tested_player": side,
            "subject_id": contract["subject_id"], "controller_id": contract["controller_id"],
            "source_id": contract["source_id"], "config_id": contract["config_id"],
            "opponent_rng_key": None, "opponent_rng_spec": None,
            "randomness_matching": result.get("randomness_matching"),
            "role": event.get("role"), "split_partition": event.get("split_partition"),
            "dataset_split_id": event.get("dataset_split_id"),
            "independent_validation": verdict, "source": source}


def counterfactual_row(event, primaries, job, contract, source):
    require(job["condition"] not in ("clean", "sham"), "Unexpected clean/sham counterfactual record")
    require(event.get("counted_in_common_500") is False, "Replay counted as primary selection")
    primary = primaries.get(event.get("fault_event_id"))
    require(primary is not None and primary["case_id"] == event.get("case_id"), "Counterfactual lacks its exact fault event/input")
    definition = {"kind": "matched_clean_counterpart", "subject_id": contract["subject_id"],
                  "controller_id": contract["controller_id"], "case_id": primary["case_id"],
                  "seed": primary["seed"], "opponent": primary["opponent"], "endpoint": primary["endpoint"],
                  "oracle": contract["oracle_id"], "oracle_source_sha256": contract["oracle_source_sha256"],
                  "source_id": contract["source_id"]}
    require(event.get("clean_asset_id") == fingerprint(definition), "Clean replay asset ID contradicts same-input execution contract")
    faulty, clean = checked_verdict(event.get("fault_verified")), checked_verdict(event.get("clean_verified"))
    require(faulty == primary["independent_validation"], "Counterfactual faulty verdict differs from primary")
    require(event.get("induced_failure") is (faulty["verified_failure"] and not clean["verified_failure"]), "Inconsistent induced-failure label")
    require(event.get("inherited_failure") is (faulty["verified_failure"] and clean["verified_failure"]), "Inconsistent inherited-failure label")
    return {"framework": "STARLA", "condition": job["condition"], "tester_rep": job["tester_rep"],
            "job_id": job["job_id"], "event_id": event["event_id"], "fault_event_id": event["fault_event_id"],
            "case_id": primary["case_id"], "clean_asset_id": event["clean_asset_id"],
            "clean_asset_definition": definition, "fault_verified": faulty, "clean_verified": clean,
            "induced_failure": event["induced_failure"], "inherited_failure": event["inherited_failure"],
            "fault_status": event.get("fault_status"), "component_reads": event.get("component_reads"),
            "internal_changes": event.get("internal_changes"),
            "tested_action_sequence_changed": event.get("tested_action_sequence_changed"),
            "randomness_coupling": event.get("randomness_coupling"),
            "raw_clean_asset_read": False, "clean_outcome_status": "saved_verified_verdict_not_raw_trace_replayed",
            "source": source}


def extract_one_job(results_root, job, contract):
    job_root = Path(results_root) / "jobs" / digest(job["job_id"], "job ID")
    definition_raw = read_bytes(job_root / "definition.json", MAX_METADATA_BYTES)
    require(sha256(definition_raw) == job["definition_sha256"], "Definition bytes differ from pinned review")
    definition = strict_json(definition_raw)
    require(fingerprint(definition) == job["job_id"], "Definition-to-job identity differs")
    for key, expected in (("framework", "STARLA"), ("condition", job["condition"]),
                          ("tester_rep", job["tester_rep"]), ("config", contract["config_id"]), ("source", contract["source_id"])):
        require(definition.get(key) == expected, "Definition field mismatch: " + key)
    require(definition.get("subject", {}).get("subject_id") == contract["subject_id"]
            and definition["subject"].get("controller_id") == contract["controller_id"], "Definition subject differs")
    index_path, index_raw, index = select_completed_index(job_root, job, contract)
    primaries, pairs, receipts = {}, [], []
    event_number, raw_bytes, noncommon = 0, len(definition_raw) + len(index_raw), 0
    pair_fault_ids = set()
    for commit in index["commits"]:
        relative = commit["events_path"]
        compressed = read_bytes(job_root / relative, MAX_CHUNK_BYTES)
        require(sha256(compressed) == commit["events_sha256"], "Saved event chunk checksum mismatch: " + relative)
        with gzip.GzipFile(fileobj=io.BytesIO(compressed), mode="rb") as stream:
            decoded = stream.read(MAX_DECOMPRESSED_BYTES + 1)
        require(len(decoded) <= MAX_DECOMPRESSED_BYTES, "Expanded JSON chunk exceeds bounded read")
        payload = strict_json(decoded)
        require(payload.get("schema") == contract["schema_version"] and payload.get("identity") == job["job_id"]
                and payload.get("parent") == commit["parent"] and payload.get("number") == commit["number"], "Foreign or reordered JSON event chunk")
        events = payload.get("events")
        require(isinstance(events, list) and len(events) == commit["event_count"], "Chunk event count mismatch")
        receipt = {"path": relative, "sha256": commit["events_sha256"], "bytes": len(compressed),
                   "commit_id": commit["commit_id"], "event_count": len(events)}
        receipts.append(receipt)
        raw_bytes += len(compressed)
        for event in events:
            check_event_envelope(event, event_number, job, contract)
            event_number += 1
            source = {"events_path": relative, "events_sha256": commit["events_sha256"], "commit_id": commit["commit_id"]}
            if event.get("record_type") == "execution":
                require(type(event.get("common_endpoint_eligible")) is bool, "Missing eligibility flag")
                if event["common_endpoint_eligible"]:
                    row = primary_row(event, job, contract, source)
                    require(row["event_id"] not in primaries, "Duplicate primary event")
                    primaries[row["event_id"]] = row
                else:
                    noncommon += 1
            elif event.get("record_type") == "counterfactual":
                pair = counterfactual_row(event, primaries, job, contract, source)
                require(pair["fault_event_id"] not in pair_fault_ids, "Duplicate counterfactual for one primary occurrence")
                pair_fault_ids.add(pair["fault_event_id"])
                pairs.append(pair)
    primary_list = sorted(primaries.values(), key=lambda row: row["charged_index"])
    expected = job["expected_primary_executions"]
    require(len(primary_list) == expected and noncommon == 0, "Completed STARLA primary cohort is not the pinned 500 common executions")
    require([row["charged_index"] for row in primary_list] == list(range(1, expected + 1)), "Missing or duplicate chronological primary occurrence")
    require([row["event_index"] for row in primary_list] == sorted(row["event_index"] for row in primary_list), "Charged and journal execution orders disagree")
    required_pairs = expected if job["condition"] not in ("clean", "sham") else 0
    require(len(pairs) == required_pairs, "Counterfactual coverage differs from saved protocol")
    if required_pairs:
        require(pair_fault_ids == set(primaries), "Counterfactuals do not cover the selected primary events")
    # The selected completed snapshot must still be the exact same bytes.
    require(read_bytes(index_path, MAX_METADATA_BYTES) == index_raw, "Selected completed index changed during extraction")
    require(read_bytes(job_root / "definition.json", MAX_METADATA_BYTES) == definition_raw, "Definition changed during extraction")
    audit = {"job_id": job["job_id"], "condition": job["condition"], "tester_rep": job["tester_rep"],
             "status": "verified_saved_payload", "selected_index": index_path.name,
             "index_sha256": sha256(index_raw), "definition_sha256": sha256(definition_raw),
             "last_commit": job["last_commit"], "commits_read": len(index["commits"]),
             "event_records_read": event_number, "primary_occurrences": len(primary_list),
             "distinct_case_ids": len({row["case_id"] for row in primary_list}),
             "distinct_history_ids": len({row["history_id"] for row in primary_list}),
             "counterfactual_records": len(pairs), "first_pass_input_bytes": raw_bytes,
             "checkpoint_bytes_read": 0, "reusable_asset_files_read": 0, "input_receipts": receipts}
    return primary_list, pairs, audit


def _copy_new_export(output, destination_parent):
    parent = Path(destination_parent).expanduser().absolute()
    # Directory creation is restricted to the explicitly requested export parent.
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / output.name
    target.mkdir(exist_ok=False)
    for source in sorted(output.iterdir()):
        require(source.is_file(), "Unexpected non-file in new local export")
        with source.open("rb") as incoming, (target / source.name).open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
        require(sha256(source.read_bytes()) == sha256((target / source.name).read_bytes()), "New Drive export copy failed byte verification")
    return target


def extract_saved_inputs(contract, results_root=None, local_output_parent=None, copy_to_drive_parent=None):
    validate_contract(contract)
    results_root = Path(results_root or contract["source_results_root"]).expanduser().absolute()
    base = Path(local_output_parent or ("/content" if Path("/content").is_dir() else Path.cwd())).expanduser().absolute()
    require(base.is_dir(), "Local output parent must already exist")
    require(os.path.commonpath((str(results_root), str(base))) != str(results_root), "Output must be outside the source campaign")
    if copy_to_drive_parent:
        candidate = Path(copy_to_drive_parent).expanduser().absolute()
        require(os.path.commonpath((str(results_root), str(candidate))) != str(results_root), "Drive output must be outside the source campaign")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = Path(tempfile.mkdtemp(prefix="Connect4_STARLA_S85_saved_inputs_" + stamp + "_", dir=str(base)))
    print("STARTED — saved STARLA-v2 input extraction; no experiments or report rerun.", flush=True)
    print("Source:", results_root, flush=True)
    print("New local output:", output, flush=True)
    print("Drive is not mounted/remounted by this code. No checkpoint or reusable-asset files are read.", flush=True)
    primary_part = output / "selected_inputs.jsonl.gz.incomplete"
    pairs_part = output / "counterfactual_references.jsonl.gz.incomplete"
    audits, total, pair_total = [], 0, 0
    started = time.monotonic()
    try:
        with primary_part.open("xb") as raw_primary, pairs_part.open("xb") as raw_pairs:
            with gzip.GzipFile(fileobj=raw_primary, mode="wb", mtime=0, filename="") as prim_out, gzip.GzipFile(fileobj=raw_pairs, mode="wb", mtime=0, filename="") as cf_out:
                for number, job in enumerate(contract["jobs"], 1):
                    rows, pairs, audit = extract_one_job(results_root, job, contract)
                    for row in rows:
                        prim_out.write(canonical(row) + b"\n")
                    for row in pairs:
                        cf_out.write(canonical(row) + b"\n")
                    audits.append(audit)
                    total += len(rows)
                    pair_total += len(pairs)
                    print(f"[{number:02d}/50] {job['condition']} rep {job['tester_rep']}: {len(rows)} saved inputs; {audit['distinct_case_ids']} distinct; elapsed {time.monotonic()-started:.0f}s", flush=True)
        require(total == contract["expected_total_primary_executions"] == 25000 and pair_total == 15000, "Wrong final saved-record coverage")
        primary_part.rename(output / "selected_inputs.jsonl.gz")
        pairs_part.rename(output / "counterfactual_references.jsonl.gz")
        write_new_json(output / "extraction_contract.json", contract)
        audit = {"schema": "connect4_starla_v2_saved_input_payload_export_v1", "status": "complete_verified_saved_payload",
                 "source_results_root": str(results_root), "source_campaign_id": contract["source_campaign_id"],
                 "source_review_sha256": contract["source_review_sha256"], "jobs_verified": len(audits),
                 "primary_occurrences": total, "counterfactual_references": pair_total,
                 "experiments_executed": 0, "existing_source_files_modified": False, "checkpoint_bytes_read": 0,
                 "reusable_asset_files_read": 0, "raw_clean_counterfactual_trajectories_read": 0,
                 "selection_identity": "flat top-origin row-major 42-cell board plus side to play; history retained separately",
                 "pairing_limit": "Condition runs have different tester/execution seeds; repetition labels alone are not matching.",
                 "counterfactual_limit": "Stored paired verdicts and asset definitions verified; raw clean asset trajectories not reopened or replayed.",
                 "new_analysis_or_experiments": "Only saved setup reconstruction and identity/integrity checks; no policy or new game.",
                 "elapsed_seconds": time.monotonic() - started, "job_audits": audits}
        write_new_json(output / "extraction_audit.json", audit)
        members = {}
        for file in sorted(output.iterdir()):
            members[file.name] = {"bytes": file.stat().st_size, "sha256": sha256(file.read_bytes())}
        write_new_json(output / "export_manifest.json", {"status": "complete", "files": members})
        zip_path = output / (output.name + ".zip")
        with ZipFile(zip_path, mode="x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for name in [*members, "export_manifest.json"]:
                archive.write(output / name, arcname=name)
        destination = _copy_new_export(output, copy_to_drive_parent) if copy_to_drive_parent else None
        print("FINISHED — 50 pinned jobs; 25,000 saved primary input payloads. Source files unchanged.", flush=True)
        print("Upload this ZIP:", zip_path, flush=True)
        if destination:
            print("Verified new Drive export:", destination, flush=True)
        return {"status": "complete_verified_saved_payload", "output_directory": str(output),
                "zip_path": str(zip_path), "drive_output_directory": str(destination) if destination else None}
    except Exception as error:
        write_new_json(output / "INCOMPLETE_DO_NOT_USE.json", {"status": "incomplete_do_not_use_for_analysis",
                       "error_type": type(error).__name__, "error": str(error), "verified_jobs_before_failure": len(audits),
                       "existing_source_files_modified": False, "experiments_executed": 0})
        print("STOPPED — export is incomplete and must not be used for analysis. Source files were not changed.", flush=True)
        print("Failure details:", output / "INCOMPLETE_DO_NOT_USE.json", flush=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=None)
    parser.add_argument("--local-output-parent", default=None)
    parser.add_argument("--copy-to-drive-parent", default=None,
                        help="Optional explicit export parent; a unique new child directory is created.")
    options = parser.parse_args()
    require(PINNED_CONTRACT is not None, "Use the standalone generated release or call with an explicit audited contract")
    extract_saved_inputs(PINNED_CONTRACT, options.results_root, options.local_output_parent, options.copy_to_drive_parent)


if __name__ == "__main__":
    main()
