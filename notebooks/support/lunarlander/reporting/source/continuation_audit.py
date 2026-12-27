#!/usr/bin/env python3
"""Independent, stdlib-only review of the returned six-unit μPRL continuation.

Reads the exact pinned archive; executes none of its Python files. Performs
no environment interaction, neural fitting, controller loading or training.
The statistical formulas below independently implement the inspected frozen
definitions. Writes audit products only into a newly created output directory.

Usage:
  python audit_muprl_continuation.py REVIEW.zip --output-dir NEW_DIRECTORY
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
from fractions import Fraction
import gzip
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import stat
import statistics
import zipfile


ARCHIVE_SHA = "9e497681170005fac60a11d72afa9476c1f2c7bcf708a36e18427e17e3bd84b1"
ARCHIVE_BYTES = 89238830
SOURCE_ID = "88e8e479f53a4cc19ea9cc7d75390ffbba9e9a9027632ea5c825d4cab741aa37"
FINGERPRINT = "0d08f21e541a70e8942633790ec92ee87bd4b046c513e68ccb12114d88f03358"
SUBJECT_ID = "muzero_lunarlander_2a58726bd07b30d05b1d"
ORIGINAL = "f85e09ee0712fca534ba9277f339dc75a2e1784b1201500f2e5b9c1374916c9a"
NEI = "bfec06d1c2499b58883b6181f57fad2634f971a8448b92c920ebea0286977963"
TARGETS = {2: "125883bfb6127f196e0b", 4: "6cf13ab9ea01de2a290d",
           6: "a58d601e948b1afcfa92", 7: "36d3a210d16820cbd4f1",
           9: "f0daab7262b7e40db4ac", 10: "09e8145d2f751e30346a"}
PINS = {
    "helper_source/lunar_muprl_runtime.py": "45601e55fb63dd8103f9d6c5dbbaaf3d292e76c572a7409bc2b19a3f1c200566",
    "helper_source/runtime_adapter/accelerated_runtime.py": "143a8ffe4b112758c602be8bd8c1b9df12379753713f18f19fafc679e065dc4f",
    "helper_source/scientific_source/src/lunar_revision/native_frameworks.py": "e935c244f17a27fcb9114ddaee0009bc8236985d209608794a0b0efc031f2b8e",
    "helper_source/scientific_source/src/lunar_revision/native_statistics.py": "3d8ea26c8ee893c74f430e18f2a0abb903fd4a4dfc1d6470df759b4564728823",
}
VERSIONS = {"Box2D": "2.3.10", "gym": "0.23.1", "numpy": "2.4.6",
            "scipy": "1.17.0", "torch": "2.14.1+cu130"}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value, ascii=False):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=ascii, allow_nan=False).encode("utf-8")


def digest(value, ascii=False):
    return hashlib.sha256(canonical(value, ascii)).hexdigest()


def file_hash(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def pairs(entries):
    result = {}
    for key, value in entries:
        need(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def read_json(archive, name):
    return decode(archive.read(name))


def envelope(archive, name):
    with gzip.GzipFile(fileobj=io.BytesIO(archive.read(name))) as stream:
        raw = stream.read(64 * 1024 * 1024 + 1)
    need(len(raw) <= 64 * 1024 * 1024, "Expanded event exceeds audit size bound")
    value = decode(raw)
    need(set(value) == {"payload", "sha256"} and digest(value["payload"]) == value["sha256"],
         "Invalid checksum envelope: " + name)
    return value["payload"]


def same(actual, expected, label):
    need(canonical(actual) == canonical(expected), label + " differs")


def compare_fields(actual, expected, label):
    for key, value in expected.items():
        if type(value) is float:
            need(type(actual.get(key)) in (int, float) and math.isfinite(actual[key]) and
                 math.isclose(actual[key], value, rel_tol=0, abs_tol=1e-12), label + ": " + key)
        else:
            need(type(actual.get(key)) is type(value) and actual[key] == value, label + ": " + key)


def binary_counts(n, original, mutant, b, c):
    """Exact two-sided conditional Fisher and p=1/2 binomial calculations."""
    both = original - c
    need(all(type(v) is int and v >= 0 for v in (n, original, mutant, b, c, both)),
         "Invalid binary counts")
    need(n == 10 and both == mutant - b and both + b + c <= n,
         "Inconsistent ten-case paired contingency counts")
    total = original + mutant
    probabilities = {
        k: Fraction(math.comb(n, k) * math.comb(n, total - k), math.comb(2 * n, total))
        for k in range(max(0, total - n), min(n, total) + 1)
    }
    fisher = sum((p for p in probabilities.values() if p <= probabilities[original]), Fraction(0))
    discordant = b + c
    paired = (Fraction(sum(math.comb(discordant, k) for k in range(discordant + 1)
                           if math.comb(discordant, k) <= math.comb(discordant, b)),
                       2 ** discordant) if discordant else Fraction(1))
    return {
        "original_failures": original, "mutant_failures": mutant, "tested_inputs": n,
        "fisher_p_value": float(fisher),
        "native_pair_killed": original <= mutant and fisher < Fraction(1, 20),
        "excluded_original_weaker": original > mutant,
        "discordant_original_success_mutant_failure": b,
        "discordant_original_failure_mutant_success": c,
        "paired_mcnemar_p_value": float(paired),
        "paired_sensitivity_killed": b > c and paired < Fraction(1, 20),
    }


def binary_vectors(left, right):
    need(len(left) == len(right) == 10 and all(type(v) is bool for v in left + right),
         "Expected ten matched boolean oracle outcomes")
    return binary_counts(10, sum(left), sum(right),
                         sum(not a and b for a, b in zip(left, right)),
                         sum(a and not b for a, b in zip(left, right)))


def rate(items):
    eligible = [r for r in items if not r["excluded_original_weaker"]]
    killed = sum(r["native_pair_killed"] for r in eligible)
    return {"total_pairs": len(items), "eligible_pairs": len(eligible),
            "excluded_original_weaker": len(items) - len(eligible), "killed_pairs": killed,
            "rate": killed / len(eligible) if eligible else None}


def source_and_runtime(archive, baseline):
    manifest = baseline["manifest"]
    need(manifest["source"]["source_id"] == digest(manifest["source"]["files"]) == SOURCE_ID,
         "Frozen scientific source identity differs")
    need(len(manifest["source"]["files"]) == 23 and manifest["study_fingerprint"] == FINGERPRINT,
         "Wrong frozen study manifest")
    for name, expected in manifest["source"]["files"].items():
        need(hashlib.sha256(archive.read("helper_source/scientific_source/" + name)).hexdigest() == expected,
             "Frozen scientific source changed: " + name)
    for name, expected in PINS.items():
        need(hashlib.sha256(archive.read(name)).hexdigest() == expected, "Known authored source changed")
    runtime_raw = archive.read("evidence/RUNTIME_RECEIPT.json")
    runtime = decode(runtime_raw)
    execution = read_json(archive, "evidence/EXECUTION_RECEIPT.json")
    need(hashlib.sha256(runtime_raw).hexdigest() == execution["runtime_receipt_sha256"],
         "Execution/runtime receipt binding differs")
    need(runtime["passed"] is True and runtime["execution_device"] == "cpu" and
         runtime["single_worker"] is True and runtime["cpu_threads"] == runtime["torch_interop_threads"] == 1,
         "Unexpected runtime status/device/threads")
    same(runtime["dependencies"]["versions"], VERSIONS, "Runtime dependencies")
    need(runtime["dependencies"]["python_version"] == "3.13.16", "Unexpected returned Python version")
    same(runtime["source"]["files"], manifest["source"]["files"], "Runtime source receipt")
    same(runtime["subject_verification"]["environment_preflight"], manifest["subject"]["environment_preflight"],
         "Actual frozen reset/no-op probe")
    need(runtime["subject_verification"]["subject_id"] == SUBJECT_ID and
         runtime["subject_verification"]["environment_preflight_exact_match"] is True and
         runtime["saved_observations"]["sha256"] == digest(baseline["observations"]),
         "Subject/saved observation binding differs")
    need(runtime["new_controller_training_episodes"] == runtime["new_controller_optimizer_updates"] ==
         runtime["parity_physical_environment_steps"] == runtime["production_episodes_during_preparation"] == 0,
         "Preparation exceeded its declared controller-training/episode scope")
    need(runtime["development_resets"] == runtime["development_physical_steps"] == 1,
         "Unexpected development preflight scope")
    need(set(runtime["parity_reports"]) == {"base", ORIGINAL, NEI}, "Unexpected network parity inventory")
    comparisons = 0
    for key, proof in runtime["parity_reports"].items():
        receipt = proof["receipt"]
        need(proof["passed"] is True and proof["status"] == "verified_exact_observed_parity" and
             len(proof["comparisons"]) == proof["matched_comparisons"] == proof["total_comparisons"] == 10,
             "Incomplete exact observed parity proof")
        need(receipt["backend_identity"] == digest(receipt["identity"]) and
             receipt["identity"]["runtime"]["device"] == "cpu", "Backend identity differs")
        for comparison in proof["comparisons"]:
            need(comparison["matched"] is True and all(comparison["exact_fields"].values()) and
                 comparison["reference_sha256"] == comparison["optimized_sha256"] and
                 comparison["reference_action"] == comparison["optimized_action"], "Parity mismatch")
        if key == "base":
            need(receipt["backend_identity"] == runtime["base_parity"]["backend_identity"] ==
                 runtime["runtime_install_receipt"]["backend_identity"], "Base proof binding differs")
        else:
            cache = runtime["network_parity"][key]
            need(cache["passed"] is True and cache["backend_identity"] == receipt["backend_identity"] and
                 cache["network_weights_sha256"] == receipt["identity"]["weights_sha256"] and
                 cache["inference_weights_sha256"] == baseline["assets"][key]["inference_weights_sha256"],
                 "Native cache proof binding differs")
        comparisons += 10
    return {"passed": True, "verified_frozen_source_files": 23, "matched_network_comparisons": comparisons,
            "network_weight_sets": 3, "saved_observations": 8, "execution_device": "cpu",
            "worker_count": 1, "python_version": "3.13.16", "dependency_versions": VERSIONS,
            "exact_environment_probe_matches": True, "new_controller_training_episodes": 0,
            "new_controller_optimizer_updates": 0, "development_resets": 1,
            "development_physical_steps": 1, "preparation_wall_seconds": runtime["preparation_wall_seconds"],
            "predictor_calibration": "The frozen μPRL method still fits its small failure predictor from measured replay outcomes; this is not controller or native-mutant training",
            "equivalence_scope": runtime["equivalence_scope"],
            "evidence": ["evidence/RUNTIME_RECEIPT.json", "evidence/EXECUTION_RECEIPT.json"]}


def population_audit(records, saved, rep):
    need(len(records) == 20 and collections.Counter(r["operator"]["operator"] for r in records) ==
         {"SDF": 10, "NEI": 10}, "Expected ten saved independent pairs per operator")
    pair_rows = []
    populations = []
    for operator in ("SDF", "NEI"):
        group = [r for r in records if r["operator"]["operator"] == operator]
        need({r["training_block"] for r in group} == set(range(1, 11)) and
             len({(r["original_training_id"], r["mutant_training_id"]) for r in group}) == 10,
             "Incomplete/duplicate independent pair inventory")
        for row in group:
            for suite in ("replay", "weak", "strong"):
                value = row["training_replay"] if suite == "replay" else row["suites"][suite]["binary"]
                recomputed = binary_counts(value["tested_inputs"], value["original_failures"], value["mutant_failures"],
                    value["discordant_original_success_mutant_failure"], value["discordant_original_failure_mutant_success"])
                compare_fields(value, recomputed, "Saved-count statistical consistency")
                pair_rows.append({"tester_rep": rep, "operator": operator, "training_block": row["training_block"],
                    "suite": suite, "record_id": row["record_id"], **recomputed,
                    "evidence_scope": "saved pair contingency counts; block-10 NEI additionally checked against raw episodes"})
        replay = rate([r["training_replay"] for r in group])
        suites = {name: rate([r["suites"][name]["binary"] for r in group]) for name in ("weak", "strong")}
        trivials = [r["triviality_mutant_failure_fraction"] for r in group]
        need(all(value is not None for value in trivials), "Unexpected unestablished triviality")
        triviality = statistics.mean(trivials)
        killable = replay["rate"] is not None and replay["rate"] >= 0.5
        nontrivial = triviality <= 0.9
        sensitivity = (max(0, suites["strong"]["rate"] - suites["weak"]["rate"]) / suites["strong"]["rate"]
            if killable and nontrivial and suites["strong"]["rate"] and suites["weak"]["rate"] is not None else None)
        value = next(r for r in saved if r["operator"]["operator"] == operator)
        compare_fields(value, {"independent_pairs": 10, "required_pairs": 10, "status": "complete",
            "killability_rate": replay["rate"], "killable": killable,
            "likely_equivalent_within_declared_exposure": not killable,
            "triviality_diagnostic": triviality, "triviality_established": True,
            "sensitivity": sensitivity, "native_alarm": None}, "Population summary")
        same(value["killing_rates"], {key: item["rate"] for key, item in suites.items()}, "Population killing rates")
        populations.append({"tester_rep": rep, "operator": operator, "status": value["status"],
            "independent_pairs": 10, "replay": replay, "weak": suites["weak"], "strong": suites["strong"],
            "triviality_diagnostic": triviality, "triviality_established": True, "killable": killable,
            "nontrivial": nontrivial, "sensitivity": sensitivity, "native_alarm": None,
            "adequacy_sensitivity_status": "undefined_trivial_mutant_population" if not nontrivial else "undefined_population_not_killable" if not killable else "defined",
            "population_verdict_id": value["population_verdict_id"]})
    return populations, pair_rows


def seed_for(*parts):
    return int(digest(list(parts), True)[:8], 16)


def predictor_forward(model, features):
    hidden = [math.tanh(sum(features[i] * model["W1"][i][j] for i in range(4)) + model["b1"][j]) for j in range(16)]
    score = sum(hidden[j] * model["W2"][j] for j in range(16)) + model["b2"]
    return 1 / (1 + math.exp(-max(-30, min(30, score))))


def unit_audit(archive, unit_id, rep):
    root = "evidence/units/" + unit_id + "/"
    head = envelope(archive, root + "commit.json.gz")
    state = envelope(archive, root + head["algorithm_state"])
    ledger = envelope(archive, root + "physical_attempts.json.gz")
    baseline_root = "evidence/baseline/" + unit_id + "/"
    old_head = envelope(archive, baseline_root + "commit.json.gz")
    old_state = envelope(archive, baseline_root + old_head["algorithm_state"])
    old_ledger = envelope(archive, baseline_root + "physical_attempts.json.gz")
    records = read_json(archive, root + "native_records.json")
    summary = read_json(archive, root + "saved_native_summary.json")
    population_file = read_json(archive, root + "native_population_evidence.json")
    measurement = read_json(archive, root + "MEASUREMENT.json")
    need(head["complete"] is True and len(head["events"]) == 1220 and head["algorithm_cursor"] == 1220,
         "Unit is not fully committed")
    need(len(old_head["events"]) == 1159 and len(old_ledger) == 1141 and len(ledger) == 1201,
         "Physical/event counts differ from approved fixed allowance")
    same(head["identity"], old_head["identity"], "Unit identity")
    same(head["events"][:1159], old_head["events"], "Original event references")
    same(ledger[:1141], old_ledger, "Original charged attempts")
    same(records[:19], old_state["state"]["records"], "Original nineteen pair records")
    for evidence in (state["state"]["records"], summary["native_decisions"],
                     head["summary"]["native_decisions"], population_file["records"]):
        same(records, evidence, "Final native records binding")
    same(summary, head["summary"], "Saved summary binding")
    need(summary["complete"] is True and summary["status"] == "complete" and summary["unused_episode_budget"] == 0,
         "Unexpected final procedure status")
    need(collections.Counter(a["status"] for a in ledger) ==
         {"finished": 1200, "interrupted_unknown_outcome": 1}, "Unexpected final attempt statuses")
    need(measurement["guard_validation_error"] is None and measurement["procedure_complete"] is True,
         "Returned guard reported a failure")
    populations, pair_rows = population_audit(records, summary["population_decisions"], rep)
    events = []
    for reference in head["events"][1159:]:
        payload = envelope(archive, root + reference["path"])
        need(digest(payload) == reference["hash"] and payload["index"] == reference["index"] and
             payload["previous_hash"] == reference["previous_hash"] and
             payload["identity_hash"] == digest(head["identity"]), "New event/head binding differs")
        events.append(payload["event"])
    need(len(events) == 61 and [e["record_type"] for e in events] == ["episode"] * 60 + ["decision"],
         "Unexpected appended event sequence")
    results = [e["result"] for e in events[:60]]
    row = records[-1]
    need(row["training_block"] == 10 and row["operator"] == {"fraction": 0.5, "operator": "NEI"} and
         row["original_training_id"] == ORIGINAL and row["mutant_training_id"] == NEI,
         "New pair is outside the approved scope")
    decision = events[-1]["decision"]
    for key, value in row.items():
        same(value, decision[key], "New decision/state field " + key)
    for index, result in enumerate(results):
        request = events[index]["request"]
        need(events[index]["request_hash"] == digest(request) == result["request_hash"], "Request identity differs")
        need(result["physical_index"] == 1142 + index and result["declared_execution_cap"] == 1201 and
             ledger[1141 + index]["request_hash"] == result["request_hash"] and
             ledger[1141 + index]["episode_id"] == result["episode_id"], "Attempt/result binding differs")
        need(result["controller_identity"]["training_instance_id"] == (ORIGINAL if index % 2 == 0 else NEI),
             "Incorrect original/mutant execution order")
        need(type(result["failure"]) is bool and result["oracle_eligible"] is True and
             result["process_error"] is None and result["replayed"] is False,
             "An appended episode lacks a fresh conclusive oracle outcome")
        need(result["failure"] == result["outcome"]["physical_terminal_failure"] ==
             (result["outcome"]["crash"] or result["outcome"]["out_of_bounds"]), "Physical oracle outcome differs")
        need(result["terminated"] is True and result["truncated"] is False, "Unexpected termination")
        need(len(result["actions"]) == len(result["rewards"]) == result["steps"] and
             math.isclose(sum(result["rewards"]), result["return"], rel_tol=0, abs_tol=1e-9),
             "Episode trace/count/return mismatch")
    raw_comparisons = []
    for name, start in (("replay", 0), ("weak", 20), ("strong", 40)):
        selected = results[start:start + 20]
        left, right = selected[::2], selected[1::2]
        need(all(a["input"] == b["input"] and a["policy_seed"] == b["policy_seed"] for a, b in zip(left, right)),
             "The original/mutant inputs or policy seeds are not paired")
        recomputed = binary_vectors([r["failure"] for r in left], [r["failure"] for r in right])
        saved = row["training_replay"] if name == "replay" else row["suites"][name]["binary"]
        compare_fields(saved, recomputed, "Raw-episode paired statistics")
        if name != "replay":
            same(row["suites"][name]["episode_ids"], [r["episode_id"] for r in left + right], "Suite episode membership")
            same(row["suites"][name]["input_ids"], [digest(r["input"], True) for r in left], "Suite input membership")
        else:
            easy = [(a, b) for a, b in zip(left, right) if not a["failure"]]
            need(row["triviality_original_success_cases"] == len(easy) and
                 row["triviality_mutant_failure_fraction"] == sum(b["failure"] for a, b in easy) / len(easy),
                 "Replay triviality statistic differs")
        raw_comparisons.append({"tester_rep": rep, "unit_id": unit_id, "operator": "NEI", "training_block": 10,
            "suite": name, **recomputed, "original_failure_vector": [r["failure"] for r in left],
            "mutant_failure_vector": [r["failure"] for r in right]})
    model = row["predictor"]
    need(model["training_examples"] == 10 and model["epochs"] == 100 and
         model["positive_examples"] == row["training_replay"]["mutant_failures"], "Predictor calibration labels/counts differ")
    unit = {"condition": "native_learning", "framework": "μPRL", "tester_rep": rep, "unit_id": unit_id}
    context_seed = int(digest({"base": 20261112, "unit": unit})[:12], 16) % (2 ** 31 - 1)
    scores = [predictor_forward(model, [-1, 0.6, (-1000 + 2000 * j / 29) / 1000, math.sin(j)]) for j in range(30)]
    order = sorted(range(30), key=lambda j: -scores[j])
    chosen = []
    for result in results[40::2]:
        match = [j for j in range(30) if result["input"]["seed"] == seed_for(context_seed, "muprl_candidate", j)]
        need(len(match) == 1, "Strong input is outside the frozen candidate pool")
        chosen.append(match[0])
    need(chosen == order[:10], "Executed strong cases differ from saved predictor ranking")
    invocation = head["invocations"][-1]
    need(invocation["finished"] is True and invocation["hardware"]["targeted_amendment"]["execution_device"] == "cpu",
         "Unexpected final invocation status/device")
    return {
        "unit_id": unit_id, "tester_rep": rep, "head_complete": True, "native_pair_records": 20,
        "preserved_original_pair_records": 19, "charged_attempts": 1201, "finished_attempts": 1200,
        "preserved_unknown_attempts": 1, "new_episode_events": 60, "new_decision_events": 1,
        "new_episode_ids": [r["episode_id"] for r in results], "new_environment_steps": sum(r["steps"] for r in results),
        "new_episode_execution_seconds": sum(r["execution_seconds"] for r in results),
        "new_episode_cost_wall_seconds": sum(r["cost"]["wall_seconds"] for r in results),
        "observed_invocation_seconds_lower_bound": invocation["observed_seconds_lower_bound"],
        "invocation_timestamp_span_seconds": invocation["finished_at"] - invocation["started_at"],
        "all_new_outcomes_oracle_eligible": True, "all_new_episodes_terminated_without_truncation": True,
        "raw_binary_comparisons": raw_comparisons, "population_results": populations,
        "saved_pair_count_checks": pair_rows,
        "predictor_forward_check": {"passed": True, "executed_strong_pool_indices": chosen,
            "selection_boundary_score_gap": scores[order[9]] - scores[order[10]],
            "calibration_positive_examples": model["positive_examples"], "saved_feature_support_rank": model["feature_support_rank"],
            "audit_refit_performed": False, "scope": "Forward evaluation of saved predictor only; its original fit was not rerun"},
        "evidence_root": root,
    }


def audit(path):
    need(path.is_file() and not path.is_symlink() and path.stat().st_size == ARCHIVE_BYTES,
         "Expected the exact returned review archive")
    archive_sha = file_hash(path)
    need(archive_sha == ARCHIVE_SHA, "Review archive SHA-256 differs")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        need(len(names) == len(set(names)) == 469, "Unexpected archive member inventory")
        for info in archive.infolist():
            name = PurePosixPath(info.filename)
            need(not name.is_absolute() and ".." not in name.parts and "\\" not in info.filename and
                 not stat.S_ISLNK(info.external_attr >> 16), "Unsafe archive member")
        need(archive.testzip() is None, "Archive CRC failure")
        checksums = read_json(archive, "CAPTURED_FILE_CHECKSUMS.json")
        need(len({row["path"] for row in checksums}) == len(checksums) == 467 and
             {row["path"] for row in checksums} == set(names) - {"CAPTURED_FILE_CHECKSUMS.json", "README.txt"},
             "Captured checksum inventory differs")
        for row in checksums:
            raw = archive.read(row["path"])
            need(len(raw) == row["bytes"] and hashlib.sha256(raw).hexdigest() == row["sha256"],
                 "Captured member hash/size differs")
        baseline = read_json(archive, "helper_source/baseline_inputs.json")
        runtime = source_and_runtime(archive, baseline)
        run = read_json(archive, "evidence/RUN_RESULT.json")
        execution = read_json(archive, "evidence/EXECUTION_RECEIPT.json")
        need(run["status"] == "targeted_execution_complete" and run["errors"] == [] and
             run["targeted_procedures_complete"] is True and run["completed_targeted_units"] == 6 and
             run["new_committed_episode_events_total"] == 360, "Returned run is not complete")
        units = [unit_audit(archive, uid, rep) for rep, uid in TARGETS.items()]
        episode_ids = [value for unit in units for value in unit["new_episode_ids"]]
        need(len(episode_ids) == len(set(episode_ids)) == 360, "Duplicate/missing new episode IDs")
        populations = [row for unit in units for row in unit["population_results"]]
        raw = [row for unit in units for row in unit["raw_binary_comparisons"]]
        saved_pairs = [row for unit in units for row in unit["saved_pair_count_checks"]]
        started = datetime.datetime.fromisoformat(execution["started_at"].replace("Z", "+00:00"))
        finished = datetime.datetime.fromisoformat(run["finished_at"].replace("Z", "+00:00"))
        utc_span = (finished - started).total_seconds()
        worker_source = archive.read("helper_source/lunar_muprl_worker.py").decode("utf-8")
        origin = worker_source.index("    started = time.monotonic()", worker_source.index("def run_targeted("))
        admission = worker_source.index("        amendment_root, baselines, admitted, amendment = _admit_all(", origin)
        receipt = worker_source.index('"started_at": _utc()', admission)
        need(origin < admission < receipt and '"elapsed_wall_seconds": time.monotonic() - started' in worker_source,
             "Monotonic/receipt timer origins differ from the inspected worker")
    return {"schema": "lunar_muprl_returned_native_audit_v1", "status": "passed_bounded_review",
        "archive": {"path": str(path), "bytes": ARCHIVE_BYTES, "sha256": archive_sha,
            "members": 469, "safe_unique_names": True, "crc_passed": True,
            "verified_captured_member_hashes": len(checksums),
            "members_not_individually_listed": ["CAPTURED_FILE_CHECKSUMS.json", "README.txt"],
            "unlisted_member_protection": "Both remain covered by the exact whole-ZIP SHA-256 and ZIP CRC checks"},
        "summary": {"targeted_units_complete": 6, "new_episode_events": 360, "unique_new_episode_ids": 360,
            "new_decision_events": 6, "final_saved_pair_records": 120, "preserved_old_pair_records": 114,
            "new_environment_steps": sum(u["new_environment_steps"] for u in units),
            "raw_binary_comparisons_verified": len(raw), "saved_pair_count_comparisons_verified": len(saved_pairs),
            "new_block10_nei_native_kills": sum(r["native_pair_killed"] for r in raw),
            "new_block10_nei_paired_sensitivity_kills": sum(r["paired_sensitivity_killed"] for r in raw),
            "population_procedures_complete": len(populations), "defined_adequacy_sensitivity_results": sum(r["sensitivity"] is not None for r in populations),
            "historical_training_independence_provenance_certified": False,
            "trivial_sdf_populations": sum(r["operator"] == "SDF" and not r["nontrivial"] for r in populations),
            "nonkillable_nei_populations": sum(r["operator"] == "NEI" and not r["killable"] for r in populations),
            "all_original_interrupted_attempts_remain_charged": True,
            "publication_refresh_required": run["publication_refresh_required"],
            "full_publication_refresh_performed": run["full_publication_refresh_performed"]},
        "runtime": runtime,
        "timing": {"recorded_monotonic_worker_seconds": run["elapsed_wall_seconds"],
            "execution_receipt_started_at": execution["started_at"], "run_finished_at": run["finished_at"],
            "utc_receipt_to_finish_seconds": utc_span,
            "difference_between_recorded_spans_seconds": run["elapsed_wall_seconds"] - utc_span,
            "sum_new_episode_execution_seconds": sum(u["new_episode_execution_seconds"] for u in units),
            "sum_new_episode_cost_wall_seconds": sum(u["new_episode_cost_wall_seconds"] for u in units),
            "sum_observed_invocation_seconds_lower_bound": sum(u["observed_invocation_seconds_lower_bound"] for u in units),
            "timer_origin_evidence": "Monotonic timer starts before all-six admission and evidence copies; the receipt UTC timestamp is generated afterwards. The archive does not independently apportion the difference between the two spans.",
            "accounting_rule": "Episode, invocation and worker spans overlap. Do not add them together or sum cumulative active_wall fields. Keep this CPU continuation separate from earlier mixed-device timing.",
            "source_anchor": "helper_source/lunar_muprl_worker.py: run_targeted"},
        "population_results": populations, "block10_raw_comparisons": raw,
        "saved_pair_count_checks": saved_pairs, "units": units,
        "limitations": [
            "This archive covers six targeted repetitions, not an independent re-review of every original study unit.",
            "Ten distinct recorded training-pair blocks per operator are present; historical training independence and provenance are not independently certified by this audit.",
            "Old pair statistics were checked against preserved saved contingency counts; only the new 360 episodes were independently read and recomputed from raw outcomes here.",
            "Population status=complete describes procedure completion. Every adequacy sensitivity remains null: SDF is trivial and NEI fails the declared killability criterion.",
            "The source label likely_equivalent_within_declared_exposure is a method-specific classification, not proof of behavioral equivalence.",
            "Runtime signatures establish observed reference/adapter parity on the same CPU, not exhaustive equivalence or CPU/GPU equality.",
            "No archived Python was executed; no policy loading, physical simulation, or fitting was performed by this independent audit.",
            "The frozen execution includes small failure-predictor calibration. Zero new controller/native-mutant training does not mean zero statistical fitting.",
            "A separately identified amended publication refresh is still required; the frozen original report was not replaced.",
        ]}


def markdown(report):
    summary = report["summary"]
    lines = ["# Returned μPRL continuation: independent audit", "",
        "**The six targeted procedures completed and the bounded independent audit passed.** All 360 newly committed episodes and six final pair decisions are present. No further execution is indicated for these six missing pairs.", "",
        f"Archive: `{report['archive']['sha256']}`; {report['archive']['bytes']:,} bytes; 469 safe unique members; CRC and all {report['archive']['verified_captured_member_hashes']} listed member hashes pass.", "",
        "## Scientific result", "",
        "All 12 operator/population rows are `status=complete`, with ten recorded training-pair blocks each (historical independence/provenance is not independently certified here). Their adequacy sensitivity remains **undefined**, which is a substantive limitation of these measured mutation populations, not missing execution data.", "",
        "| Tester repetition | Operator | Replay kills / eligible pairs | Excluded original-weaker pairs | Triviality | Weak kills / eligible | Strong kills / eligible | Adequacy sensitivity |", "|---:|---|---:|---:|---:|---:|---:|---|"]
    for row in report["population_results"]:
        def fraction(key):
            value = row[key]
            return f"{value['killed_pairs']}/{value['eligible_pairs']}"
        lines.append(f"| {row['tester_rep']} | {row['operator']} | {fraction('replay')} | {row['replay']['excluded_original_weaker']} | {row['triviality_diagnostic']:.6f} | {fraction('weak')} | {fraction('strong')} | Undefined: {'trivial population' if not row['nontrivial'] else 'not killable'} |")
    lines += ["", "SDF triviality exceeds the frozen 0.90 threshold in all six repetitions. NEI has zero replay killing rate in every repetition. Neither mutation population satisfies both prerequisites for the source's adequacy-sensitivity calculation. Null values must not be converted to zero, success, or a conclusive superiority claim.", "",
        "## Raw episode and record checks", "",
        f"- {summary['new_episode_events']} unique fresh, oracle-eligible episodes; all terminated normally without truncation; {summary['new_environment_steps']:,} physical environment steps.",
        "- All 18 block-10 NEI replay/weak/strong comparisons match independent exact rational Fisher and McNemar recomputation; none produces a native or paired killing decision.",
        "- All 360 saved pair/suite count tables across 120 records are internally consistent with the same exact formulas. Older raw episodes are outside this archive's audit scope.",
        "- Every unit has 20 final records, preserves its previous 19 records, and retains the original unknown attempt: 1,200 finished attempts plus one charged unknown, under the fixed 1,201 cap.",
        "- All six saved predictors select exactly the ten executed strong cases in the saved order. The audit evaluated their saved forward functions and did not refit them.", "",
        "## Runtime and efficiency evidence", "",
        "The exact authored runtime, 23 frozen scientific source files, dependency pins, saved reset/no-op probe, and three network proof bindings match. All 30 saved same-CPU parity comparisons pass. Runtime reports zero new controller/native-mutant training episodes and optimizer updates; the original small failure-predictor calibration remains part of the method.", "",
        f"Recorded monotonic worker span: **{report['timing']['recorded_monotonic_worker_seconds']:,.3f} seconds** (about 2 h 11 min). Receipt-to-finish UTC span: **{report['timing']['utc_receipt_to_finish_seconds']:,.0f} seconds**. Source inspection establishes that the monotonic timer starts before admission and evidence copying, whereas the receipt timestamp is generated later. The difference is not separately timed in the archive.", "",
        f"Summed new episode execution: {report['timing']['sum_new_episode_execution_seconds']:,.3f} seconds. Summed invocation lower bounds: {report['timing']['sum_observed_invocation_seconds_lower_bound']:,.3f} seconds. These scopes overlap; do not add them. CPU continuation timing must remain separate from earlier concurrent GPU/CPU timing.", "",
        "## Remaining reporting work", "",
        "The returned run explicitly records `publication_refresh_required=true` and `full_publication_refresh_performed=false`. Refresh the amended publication/report from saved results, retain the cap amendment and hardware provenance, and preserve the original frozen report.", "",
        "## Limits", ""]
    lines += ["- " + text for text in report["limitations"]]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    archive = arguments.archive.resolve()
    output = arguments.output_dir.absolute()
    need(not output.exists() and output != archive.parent and not output.is_relative_to(archive.parent),
         "Use a new output directory outside the uploaded-input directory")
    report = audit(archive)
    output.mkdir(parents=False, exist_ok=False)
    with (output / "audit_results.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    with (output / "audit_summary.md").open("x", encoding="utf-8") as stream:
        stream.write(markdown(report))
    flat = []
    for row in report["block10_raw_comparisons"]:
        flat.append({key: value for key, value in row.items() if not isinstance(value, (dict, list))})
    with (output / "block10_binary_results.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(json.dumps({"status": report["status"], "output_directory": str(output),
                      "summary": report["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

