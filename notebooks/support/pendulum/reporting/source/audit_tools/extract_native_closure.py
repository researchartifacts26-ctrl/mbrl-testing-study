"""Recover native PETS mutation outcomes from two independently bound saved views.

No experiment code is imported or executed. Compact receipt and record verification
is delegated to the existing read-only publication parser. Original terminal chunks
are obtained from the supplied metadata-audit archive, checked against its export
manifest AND the compact snapshot's pinned original commit index, and compared
recursively to the compact projection. Omitted fields require exact canonical hashes.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "pets_harmonized_v1/base"
sys.path.insert(0, str(BASE))
import publication_pipeline as compact

COMPACT = ROOT / "harmonization_sources/verified_analysis_v1-20261203T215305Z-1-001.zip"
AUDIT = ROOT / "pets_closure_v1/recovered_sources/PETS_Pendulum_Evidence_Audit_v1_2_20261201T144702Z.zip"
RL_STORE = "4bf04e89a3a29a104ea5b090d68550aa6ec3d5a692c78a9de40227334fbf147d"
MU_STORE = "bab277d4251b0ad567e03b41788c108230017d4cc3e8685b34947f68d5d71619"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return sha(canonical(value))


def compare_projection(projected, original, path="", checks=None):
    """Reject any discrepancy; a projection omission is a hash commitment, not data."""
    checks = [] if checks is None else checks
    if isinstance(projected, dict) and projected.get("__projection_omitted__") is True:
        check(projected.get("sha256") == digest(original), "Omission hash mismatch: " + path)
        check(projected.get("type") == type(original).__name__, "Omission type mismatch: " + path)
        check(projected.get("length") == len(original), "Omission length mismatch: " + path)
        checks.append({"path": path, "length": len(original),
                       "sha256": projected["sha256"], "verified": True})
    elif isinstance(projected, dict):
        check(isinstance(original, dict), "Dictionary expected: " + path)
        check(set(projected) == set(original), "Dictionary keys differ: " + path)
        for key in projected:
            compare_projection(projected[key], original[key], path + "/" + key, checks)
    elif isinstance(projected, list):
        check(isinstance(original, list) and len(projected) == len(original), "List mismatch: " + path)
        for i, (left, right) in enumerate(zip(projected, original)):
            compare_projection(left, right, path + "/" + str(i), checks)
    else:
        check(type(projected) is type(original) and projected == original,
              "Scalar mismatch: " + path)
    return checks


class Audit:
    def __init__(self, path):
        import zipfile
        self.path = path
        self.z = zipfile.ZipFile(path)
        names = self.z.namelist()
        check(len(names) == len(set(names)), "Duplicate audit ZIP member")
        for name in names:
            compact.relative(name)
        self.manifest_raw = self.z.read("export_manifest.json")
        manifest = compact.parse(self.manifest_raw)
        self.entries = {r["path"]: r for r in manifest["files"]}
        check(len(self.entries) == len(manifest["files"]), "Duplicate manifest entry")
        self.read_receipts = []

    def read(self, name, maximum=32 << 20):
        entry = self.entries[name]
        check(0 <= entry["bytes"] <= maximum, "Excessive audit input")
        info = self.z.getinfo(name)
        check(not info.flag_bits & 1 and info.file_size == entry["bytes"], "ZIP metadata mismatch")
        raw = self.z.read(name)
        check(sha(raw) == entry["sha256"], "Audit manifest hash mismatch: " + name)
        self.read_receipts.append({"path": name, "bytes": len(raw), "sha256": sha(raw)})
        return raw

    def raw_by_sha(self, expected, suffix):
        raw = self.read("evidence/" + expected + suffix)
        check(sha(raw) == expected, "Cached evidence is not content addressed")
        return raw

    def close(self):
        self.z.close()


def recover_terminal(audit, group, wrappers):
    st = group["store"]
    index_raw = audit.raw_by_sha(st["index_sha256"], ".json")
    index = compact.parse(index_raw)
    check(index["identity_hash"] == st["identity_hash"] == digest(index["identity"]),
          "Original index identity mismatch")
    check(index["identity"] == st["identity"], "Compact-original actor identity mismatch")
    check(len(index["chunks"]) == st["chunks_total"]
          and sum(c["event_count"] for c in index["chunks"]) == st["events_total"],
          "Original index count mismatch")
    final = index["chunks"][-1]
    check(final["path"] == "records/batch_%06d_%s.json.gz" %
          (len(index["chunks"]) - 1, final["sha256"][:16]), "Unexpected terminal chunk path")
    raw = audit.raw_by_sha(final["sha256"], ".json.gz")
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        payload_raw = stream.read((32 << 20) + 1)
    check(len(payload_raw) <= 32 << 20, "Oversized terminal payload")
    payload = compact.parse(payload_raw)
    check(payload["identity_hash"] == st["identity_hash"], "Terminal payload identity mismatch")
    start = sum(c["event_count"] for c in index["chunks"][:-1])
    check(payload["start_index"] == start, "Terminal payload index mismatch")
    check(payload["previous_hash"] == (index["chunks"][-2]["sha256"] if len(index["chunks"]) > 1 else None),
          "Terminal preceding hash mismatch")
    check(len(payload["events"]) == final["event_count"], "Terminal payload count mismatch")
    pws = {w["provenance"]["event_index"]: w for w in wrappers}
    omission_checks = []
    events = []
    for offset, event in enumerate(payload["events"]):
        w = pws[start + offset]
        check(w["provenance"]["raw_chunk_sha256"] == final["sha256"], "Compact terminal SHA mismatch")
        omission_checks.extend(compare_projection(w["record"], event))
        events.append(event)
    check(len(events) == 1 and events[0]["record_type"] == "method_summary", "Expected one terminal summary")
    return events[0], {"store_id": st["store_id"], "source": st["source"],
                       "framework": st["identity"]["framework"],
                       "stage": st["identity"]["stage"],
                       "training_block": st["identity"].get("training_block"),
                       "identity_hash": st["identity_hash"], "index_path": st["index_path"],
                       "index_sha256": st["index_sha256"], "raw_chunk_path": final["path"],
                       "raw_chunk_sha256": final["sha256"], "event_index": start,
                       "omission_checks": omission_checks,
                       "terminal_projection_matches_full_original": True}


def population_decision(summary):
    decisions = summary["summary"]["native_decisions"]
    check(len(decisions) == 1, "Expected one population decision")
    return decisions[0]


def mutation_verdict(tests):
    killed = sum(t.get("native_killed") is True for t in tests)
    unknown = sum(t.get("native_killed") is None for t in tests)
    if unknown:
        return "unresolved_native_statistics"
    if killed == 0:
        return "not_killed_in_any_tested_environment"
    if killed == len(tests):
        return "killed_in_every_tested_environment"
    return "nontrivial_partial_killing_eligible_for_HOM_selection"


def source_operator_table(wrappers):
    result = {}
    for w in wrappers:
        r = w["record"]
        if r.get("kind") == "operator_eligibility":
            for operator, statement in r["operators"].items():
                key = (r["framework"], operator)
                check(key not in result or result[key] == statement, "Conflicting operator eligibility")
                result[key] = statement
    return [{"framework": fw, "operator": op, "eligibility_statement": statement}
            for (fw, op), statement in sorted(result.items())]


def _write_json(path, value):
    with path.open("xb") as stream:
        stream.write(canonical(value) + b"\n")


def _write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                             if isinstance(v, (dict, list)) else v for k, v in row.items()})


def run(output, source_zip=COMPACT, audit_zip=AUDIT):
    check(not output.exists(), "Output must be a new directory")
    bindings = compact.Bindings(source_zip=source_zip.resolve())
    source = compact.Source(bindings)
    audit = Audit(audit_zip.resolve())
    receipts = []
    native_groups = {}
    all_wrappers = []
    try:
        before = compact._check_source_pins(source, bindings, lambda *a, **k: None)
        groups, counts = compact._inventory(source, bindings, lambda *a, **k: None)
        for g in groups:
            if g["store"]["identity"].get("framework") not in ("RLMutation", "μPRL"):
                continue
            ws = list(compact._wrappers(source, g, lambda *a, **k: None, {}))
            all_wrappers.extend(ws)
            native_groups[g["store"]["store_id"]] = (g, ws)

        # Read the exact supplied terminal chunks. No statistical results are regenerated.
        rl_group, rl_ws = native_groups[RL_STORE]
        rl_summary, receipt = recover_terminal(audit, rl_group, rl_ws)
        receipts.append(receipt)
        rl = population_decision(rl_summary)
        check(rl["verdict"] == "complete" and rl["training_blocks"] == 10,
              "Unexpected RLMutation endpoint")
        projected_decision = next(w["record"] for w in rl_ws if w["record"].get("record_type") == "native_decision")
        comparison_checks = []
        for key in ("first_order_tests", "boundary_environments", "boundary_search_evidence",
                    "evidence_ids", "higher_order_results", "nontrivial_first_order_configurations"):
            comparison_checks.extend(compare_projection(projected_decision[key], rl[key], "/" + key))
        receipt["native_decision_to_terminal_field_checks"] = comparison_checks
        environment_count = len(rl["boundary_environments"])
        check(environment_count == 9 and len(rl["first_order_tests"]) == 10, "Unexpected native grid")
        first_order, first_order_summary = [], []
        for config, tests in rl["first_order_tests"].items():
            check(len(tests) == environment_count, "Missing mutant-environment result")
            for test in tests:
                check(test["environment"] == rl["boundary_environments"][test["environment_index"]],
                      "Native environment identity mismatch")
                first_order.append({"framework": "RLMutation", "source": "C", "configuration": config, **test})
            first_order_summary.append({
                "framework": "RLMutation", "source": "C", "configuration": config,
                "operator": config.split("_")[0], "training_blocks": 10,
                "native_environments": environment_count,
                "native_killed_environments": sum(t["native_killed"] is True for t in tests),
                "native_not_killed_environments": sum(t["native_killed"] is False for t in tests),
                "undefined_verdict_environments": sum(t["native_killed"] is None for t in tests),
                "native_state": mutation_verdict(tests),
                "selected_for_HOM_parent_set": config in rl["nontrivial_first_order_configurations"],
                "minimum_native_p_value": min(t["p_value"] for t in tests),
                "maximum_native_p_value": max(t["p_value"] for t in tests),
                "minimum_absolute_cohen_d": min(t["cohen_d"] for t in tests),
                "maximum_absolute_cohen_d": max(t["cohen_d"] for t in tests),
                "source_power_filter_eligible_environments": sum(t["source_power_eligible"] is True for t in tests),
                "paired_signflip_min_p": min(t["paired_exact_signflip_p_value"] for t in tests),
                "paired_signflip_max_p": max(t["paired_exact_signflip_p_value"] for t in tests),
                "native_details_recovered": True})

        mu_group, mu_ws = native_groups[MU_STORE]
        mu_summary, receipt = recover_terminal(audit, mu_group, mu_ws)
        receipts.append(receipt)
        mu = population_decision(mu_summary)
        check(mu["verdict"] == "no_eligible_nontrivial_killable_mutants"
              and mu["selected_configurations"] == [], "Unexpected μPRL endpoint")
        mu_pairs = []
        mu_block_evidence = []
        training_ledger = []
        for stid, (g, ws) in native_groups.items():
            st = g["store"]
            if st["identity"].get("framework") == "μPRL" and st["identity"].get("stage") == "native_block":
                summary, receipt = recover_terminal(audit, g, ws)
                receipts.append(receipt)
                block = summary["summary"]["block_evidence"]
                check(block["population_verdict_id"] == mu["population_verdict_id"], "μPRL population mismatch")
                projected = next(w["record"] for w in ws if w["record"].get("kind") == "muprl_block")
                receipt["block_note_to_terminal_field_checks"] = compare_projection(projected["mutants"], block["mutants"], "/mutants")
                check(len(block["mutants"]) == 10 and len(block["original_failures"]) == 25,
                      "Unexpected native replay design")
                by_id = {w["record"]["episode_id"]: w["record"] for w in ws if w["record"].get("record_type") == "episode"}
                original_rows = [by_id[e] for e in block["original_episode_ids"]]
                check([r["failure"] for r in original_rows] == block["original_failures"], "Original replay labels differ")
                for mutant in block["mutants"]:
                    rows = [by_id[e] for e in mutant["episode_ids"]]
                    check(len(rows) == 25 and [r["failure"] for r in rows] == mutant["failures"], "Mutant replay labels differ")
                    check(all(r["oracle_eligible"] is True and r["steps"] == 200 for r in rows + original_rows),
                          "Ineligible native replay episode")
                    check(all(r["failure"] == (r["task_return"] <= -300.0) for r in rows + original_rows),
                          "Native replay oracle mismatch")
                    check([r["input_id"] for r in rows] == [r["input_id"] for r in original_rows],
                          "Native original/mutant physical input mismatch")
                    result = mutant["pair_result"]
                    check(result["n"] == 25 and result["original_failures"] == sum(block["original_failures"])
                          and result["mutant_failures"] == sum(mutant["failures"]), "Pair count mismatch")
                    mu_pairs.append({"framework": "μPRL", "configuration": mutant["configuration"],
                                     "operator": mutant["operator"], "training_block": block["training_block"],
                                     "training_seed": block["training_seed"],
                                     "original_training_id": block["original_training_id"],
                                     "mutant_training_id": mutant["training_instance_id"],
                                     "original_mutant_pair_id": mutant["original_mutant_pair_id"],
                                     "training_prefix_verified_saved": mutant["training_prefix_verified"],
                                     "training_episode_counts": mutant["training_episode_counts"],
                                     "population_calibration_eligible": not result["original_weaker"],
                                     **result})
                mu_block_evidence.append(block)
            # Training consumer references are observed IDs, not claims of re-training.
            if stid in (RL_STORE, MU_STORE):
                for w in ws:
                    r = w["record"]
                    if r.get("record_type_detail") == "training_asset_consumer":
                        training_ledger.append({"framework": r["consumer"],
                                                "training_instance_id": r["training_instance_id"],
                                                "training_block": r["request"]["training_block"],
                                                "training_seed": r["request"]["training_seed"],
                                                "reused": r["reused"], "request": r["request"],
                                                "store_id": stid, **w["provenance"]})
        check(len(mu_pairs) == 100 and len(mu_block_evidence) == 10, "Missing μPRL block details")
        calibration = []
        for config, record in mu["calibration"].items():
            rows = [r for r in mu_pairs if r["configuration"] == config]
            eligible = [r for r in rows if r["population_calibration_eligible"]]
            check(len(rows) == record["observed_pairs"] == 10 and len(eligible) == record["eligible_pairs"],
                  "μPRL eligibility denominator mismatch")
            kills = sum(r["native_killed"] is True for r in eligible)
            check(kills / len(eligible) == record["kill_rate"], "μPRL native kill rate disagreement")
            calibration.append({"framework": "μPRL", "configuration": config,
                                "operator": config.split("_")[0], **record,
                                "killed_pairs_numerator": kills,
                                "not_killed_eligible_pairs": len(eligible) - kills,
                                "selected_for_generator_comparison": config in mu["selected_configurations"],
                                "classification": "not_killable_at_prespecified_population_threshold",
                                "equivalence_interpretation": "native likely_equivalent label is not proof of statistical equivalence"})
        after = compact._check_source_pins(source, bindings, lambda *a, **k: None)
        check(before == after, "Compact controls changed")

        report = {
            "version": "pets_native_closure_v1", "source_read_only": True,
            "new_experiments_started": False, "new_native_tests_computed": False,
            "native_results_recovered_from_original_saved_terminal_chunks": True,
            "all_selected_terminal_projection_checks_passed": True,
            "original_locks_accessed_or_released": False,
            "closure": {"NATIVE_OMITTED_TEST_DETAILS": "CLOSED_SAVED_ORIGINAL_DETAILS_RECOVERED_HASH_VERIFIED",
                        "RLMutation": {"first_order_configurations": 10, "operator_families": 7,
                                       "training_blocks": 10, "boundary_environments": 9,
                                       "native_tests": len(first_order),
                                       "killed_in_every_environment": sum(r["native_killed_environments"] == 9 for r in first_order_summary),
                                       "not_killed_in_any_environment": sum(r["native_killed_environments"] == 0 for r in first_order_summary),
                                       "nontrivial_first_order": len(rl["nontrivial_first_order_configurations"]),
                                       "higher_order_results": len(rl["higher_order_results"]),
                                       "boundary_search_tests": len(rl["boundary_search_evidence"])},
                        "μPRL": {"operator_configurations": 10, "operator_families": 2,
                                  "training_blocks": 10, "pair_tests_recovered": len(mu_pairs),
                                  "configurations_killable": sum(r["killable"] is True for r in calibration),
                                  "selected_configurations": mu["selected_configurations"],
                                  "mutation_score_weak": mu["mutation_score_weak"],
                                  "mutation_score_strong": mu["mutation_score_strong"],
                                  "sensitivity": mu["sensitivity"]}},
            "rules": {
                "RLMutation_native_killed": "saved source Gaussian-GLM p < 0.05 and absolute Cohen d >= 0.5",
                "RLMutation_HOM_parent": "native killed in at least one but not every tested environment; no undefined tests; cross-operator pairs only",
                "RLMutation_power": "source d-as-f eligibility and corrected two-group d/2 diagnostic preserved separately; neither silently replaces native killing rule",
                "RLMutation_dependence": "source unpaired Gaussian convention retained; matched-training exact paired sign-flip is a separate saved diagnostic",
                "RLMutation_zero_p": "saved zeros are numerical underflow, not mathematical zero probability",
                "μPRL_pair_killed": "saved two-sided Fisher p < 0.05 and original not weaker; exact McNemar retained as separate matched-input diagnostic",
                "μPRL_killable": "native killed fraction >= 0.5 among non-weaker-original training pairs",
                "μPRL_trivial": "mean mutant failure given original success > 0.9",
                "μPRL_undefined_generator": "no independently calibrated nontrivial killable configuration; scores and sensitivity stay null, not zero",
                "units": "native training blocks, configurations and boundary environments are distinct from common fixed-controller tester repetitions",
                "interpretation": "not killed is not established equivalence; killed is native behavioral distinguishability, not independent proof of a real-world fault"
            },
            "tables": {"rlmutation_first_order_summary": first_order_summary,
                       "rlmutation_first_order_tests": first_order,
                       "rlmutation_boundary_environments": [{"environment_index": i, **e} for i, e in enumerate(rl["boundary_environments"])],
                       "rlmutation_boundary_search": [{"search_order": i, "values": r["values"], **r["source_test"]} for i, r in enumerate(rl["boundary_search_evidence"])],
                       "muprl_configuration_calibration": calibration,
                       "muprl_training_pair_tests": mu_pairs,
                       "operator_eligibility": source_operator_table(all_wrappers),
                       "training_asset_consumer_ledger": training_ledger},
            "full_native_decisions": {"RLMutation": rl, "μPRL": mu},
            "muprl_block_evidence": mu_block_evidence,
            "original_terminal_receipts": receipts,
            "inputs": {"compact_source_pins": bindings.pins, "compact_commit_digest": bindings.commit_digest,
                       "audit_archive_name": audit_zip.name, "audit_export_manifest_sha256": sha(audit.manifest_raw),
                       "selected_audit_members_read_and_verified": audit.read_receipts},
        }
        output.mkdir(parents=True)
        _write_json(output / "native_closure.json", report)
        for name, rows in report["tables"].items():
            _write_csv(output / (name + ".csv"), rows)
        _write_json(output / "native_raw_targets.json", {"required_further_raw_reads": [],
                                                         "reason": "All native mutation detail omissions recovered from supplied cached terminal chunks; exact hash checks passed.",
                                                         "closed_original_targets": receipts})
        print(json.dumps(report["closure"], ensure_ascii=False, indent=2))
        print("Output:", output)
        return report
    finally:
        source.close()
        audit.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compact-zip", type=Path, default=COMPACT)
    parser.add_argument("--audit-zip", type=Path, default=AUDIT)
    arguments = parser.parse_args()
    run(arguments.output.resolve(), source_zip=arguments.compact_zip, audit_zip=arguments.audit_zip)
