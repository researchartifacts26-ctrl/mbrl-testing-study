"""Saved-evidence-only GMBT guidance and MDPMorph threshold/claim closure."""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import math
from pathlib import Path

from extract_native_closure import (Audit, COMPACT, AUDIT, check, compact, digest,
                                    recover_terminal, _write_json, _write_csv)


def summarize_condition(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)
    out = []
    for condition, group in sorted(grouped.items()):
        result = {"condition": condition, "runs": len(group)}
        for key in keys:
            values = [row[key] for row in group]
            result.update({key + "_min": min(values), key + "_max": max(values),
                           key + "_total": sum(values), key + "_mean": sum(values) / len(values)})
        out.append(result)
    return out


def run(output, source_zip=COMPACT, audit_zip=AUDIT):
    check(not output.exists(), "Output must be new")
    bindings = compact.Bindings(source_zip=source_zip.resolve())
    source, audit = compact.Source(bindings), Audit(audit_zip.resolve())
    gmbt_rows, gmbt_updates, morph_runs, morph_decisions = [], [], [], []
    thresholds, receipts, heldout_targets = {}, [], {}
    try:
        before = compact._check_source_pins(source, bindings, lambda *a, **k: None)
        groups, _ = compact._inventory(source, bindings, lambda *a, **k: None)
        for group in groups:
            store = group["store"]
            identity = store["identity"]
            framework = identity.get("framework")
            if framework not in ("GMBT", "MDPMorph") or store["kind"] != "unit":
                continue
            wrappers = list(compact._wrappers(source, group, lambda *a, **k: None, {}))
            terminal, receipt = recover_terminal(audit, group, wrappers)
            receipts.append(receipt)
            summary = terminal["summary"]
            common = {"store_id": store["store_id"], "source": store["source"],
                      "condition": identity["condition"], "tester_rep": identity["tester_rep"]}
            if framework == "GMBT":
                check(summary["variant"] == "GMBT_corrected_discrete_novelty_score_function", "Unknown GMBT variant")
                episodes = [w["record"] for w in wrappers if w["record"].get("record_type") == "episode"
                            and w["record"].get("budget_scope") == "evaluation"]
                notes = [w["record"] for w in wrappers if w["record"].get("mechanism") == "gmbt_joint_optimizer"
                         and "novelty_gradient_norm" in w["record"]]
                norms = [n["novelty_gradient_norm"] for n in notes]
                check(norms == summary["novelty_gradient_norms"], "Joint update sequence differs from terminal")
                check(len(notes) == summary["joint_updates"], "Joint update count mismatch")
                check(all(isinstance(n, (int, float)) and math.isfinite(n) and n >= 0 for n in norms), "Invalid gradient norm")
                check(sum(n > 0 for n in norms) == summary["nonzero_novelty_updates"], "Nonzero update count mismatch")
                generated = [r for r in episodes if r.get("metadata", {}).get("generator_variant") ==
                             "DDPM_score_function_terminal_novelty_v1"]
                exposed = [r for r in generated if r["metadata"]["nonzero_novelty_updates"] > 0]
                check(len(exposed) == summary["guided_executions"], "Guidance exposure count mismatch")
                check(len(episodes) == terminal["scope_counts"]["evaluation"] == 500, "Incomplete GMBT testing budget")
                gmbt_rows.append({**common, "variant": summary["variant"],
                                  "evaluation_episodes": len(episodes), "generated_episodes": len(generated),
                                  "normal_episodes": len(episodes) - len(generated),
                                  "joint_updates": len(notes), "nonzero_novelty_updates": sum(n > 0 for n in norms),
                                  "generated_after_nonzero_guidance": len(exposed),
                                  "zero_novelty_updates": sum(n == 0 for n in norms),
                                  "min_novelty_gradient_norm": min(norms),
                                  "max_novelty_gradient_norm": max(norms),
                                  "unfinished_cycle_normal": summary["unfinished_cycle"]["normal"],
                                  "unfinished_cycle_generated": summary["unfinished_cycle"]["generated"],
                                  "native_guidance_telemetry_verified": True,
                                  "benefit_relative_to_unguided_ablation_established": False})
                for order, note in enumerate(notes):
                    gmbt_updates.append({**common, "update_order": order,
                                         **{k: v for k, v in note.items() if k not in ("record_type", "note_id")}})
            else:
                assets = [w for w in wrappers if w["record"].get("mechanism") == "mdpmorph_threshold_asset"]
                check(len(assets) == 1, "One MDPMorph threshold asset expected per run")
                asset_w = assets[0]
                asset = asset_w["record"]
                key = digest(asset["thresholds"])
                if key not in thresholds:
                    thresholds[key] = {"threshold_asset_digest": key, "thresholds": asset["thresholds"],
                                       "train_input_count": asset["train_input_count"],
                                       "heldout_input_count": asset["heldout_input_count"],
                                       "calibration_executions": asset["calibration_executions"],
                                       "independent_fit_validation_executions": asset["independent_fit_validation_executions"],
                                       "assumptions": asset["assumptions"], "claim": asset["claim"],
                                       "observed_stores": []}
                thresholds[key]["observed_stores"].append(store["store_id"])
                pending = asset["held_out_results"]
                check(pending.get("__projection_omitted__") is True, "Unexpected heldout representation")
                provenance = asset_w["provenance"]
                if pending["sha256"] not in heldout_targets:
                    seq = provenance["segment_sequence"]
                    commit = next(c for c in group["commits"] if c["body"]["sequence"] == seq)
                    heldout_targets[pending["sha256"]] = {
                        "purpose": "MDPMorph disjoint held-out calibration validation details",
                        "not_required_for_claims_limited_to_empirical_thresholds_and_observed_testing_alarms": True,
                        "store_id": store["store_id"], "index_path": store["index_path"],
                        "index_sha256": store["index_sha256"], "identity_hash": store["identity_hash"],
                        **provenance,
                        "raw_chunk_path": "records/batch_%06d_%s.json.gz" %
                            (provenance["chunk_index"], provenance["raw_chunk_sha256"][:16]),
                        "compact_commit_path": commit["name"], "compact_commit_sha256": commit["sha256"],
                        "source_segment_zip_sha256": commit["body"]["source_zip_sha256"],
                        "omitted_field": {"path": "/held_out_results", **pending},
                        "threshold_asset_digest": key,
                    }
                decisions = [w["record"] for w in wrappers if w["record"].get("record_type") == "native_decision"
                             and w["record"].get("claim", "").startswith("MDPMorph_")]
                alarms = Counter()
                denominators = Counter()
                for record in decisions:
                    mr = record["claim"].removeprefix("MDPMorph_")
                    fit = asset["thresholds"][mr]
                    check(record["threshold"] == fit["threshold"] and record["direction"] == fit["direction"],
                          "Native MR threshold differs from asset")
                    expected = record["metric"] <= fit["threshold"] if fit["direction"] == "lower" else record["metric"] >= fit["threshold"]
                    check(record["verdict"] == ("violated" if expected else "pass"), "MR decision mismatch")
                    alarms[mr] += int(expected)
                    denominators[mr] += 1
                check(dict(alarms) == summary["relation_alarms"], "MR terminal alarm counts mismatch")
                check(set(denominators.values()) == {summary["metamorphic_input_groups"]} == {100}, "MR test denominator mismatch")
                morph_runs.append({**common, "variant": summary["variant"],
                                   "threshold_asset_digest": key, "metamorphic_input_groups": 100,
                                   "relation_decisions": len(decisions), "relation_alarms": dict(alarms),
                                   "native_deterministic_theorem_applicable": False,
                                   "heldout_details_projected_omitted": True})
                for mr in sorted(alarms):
                    morph_decisions.append({**common, "relation": mr, "groups": denominators[mr],
                                            "violated": alarms[mr], "pass": denominators[mr] - alarms[mr],
                                            "threshold_asset_digest": key,
                                            "threshold": asset["thresholds"][mr]["threshold"],
                                            "direction": asset["thresholds"][mr]["direction"]})
        check(len(gmbt_rows) == 50 and len(morph_runs) == 50, "Missing framework runs")
        after = compact._check_source_pins(source, bindings, lambda *a, **k: None)
        check(before == after, "Compact controls changed")
        threshold_table = [{"threshold_asset_digest": key, "observed_runs": len(asset["observed_stores"]),
                            "relation": mr, **record} for key, asset in thresholds.items()
                           for mr, record in asset["thresholds"].items()]
        tables = {"gmbt_guidance_runs": gmbt_rows,
                  "gmbt_guidance_condition_summary": summarize_condition(gmbt_rows, ["joint_updates", "nonzero_novelty_updates", "generated_after_nonzero_guidance"]),
                  "gmbt_joint_optimizer_updates": gmbt_updates,
                  "mdpmorph_numeric_thresholds": threshold_table,
                  "mdpmorph_run_summary": morph_runs,
                  "mdpmorph_relation_run_results": morph_decisions}
        result = {
            "version": "pets_guidance_morph_closure_v1", "new_experiments_started": False,
            "new_statistical_tests_performed": False, "source_read_only": True,
            "summary": {"GMBT_guidance_gap": "CLOSED_HASH_VERIFIED_TERMINAL_AND_EVENT_TELEMETRY",
                        "GMBT_runs": 50, "GMBT_updates": len(gmbt_updates),
                        "GMBT_runs_exposed_to_nonzero_guidance": sum(r["generated_after_nonzero_guidance"] > 0 for r in gmbt_rows),
                        "MDPMorph_numeric_threshold_gap": "CLOSED_COMPACT_ASSET_AND_NATIVE_DECISIONS_MATCH",
                        "MDPMorph_runs": 50, "MDPMorph_threshold_assets": len(thresholds),
                        "MDPMorph_unique_heldout_fields_not_recovered": len(heldout_targets),
                        "MDPMorph_heldout_outcome_rate_computed": False},
            "tables": tables, "mdpmorph_assets": list(thresholds.values()),
            "optional_mdpmorph_raw_targets": list(heldout_targets.values()),
            "terminal_receipts": receipts, "audit_member_reads": audit.read_receipts,
            "interpretation": [
                "GMBT is the corrected discrete terminal-novelty score-function variant, not the detached-metric artifact.",
                "Nonzero update and later generated-execution evidence demonstrates exercised guidance, not an improvement over an unguided ablation.",
                "An unfinished final cycle is budget exhaustion with 500 committed episodes, not a missing run.",
                "MDPMorph thresholds are empirical stochastic-controller regression contracts, not theorem-certified properties.",
                "Zero reference calibration alarms follow the fitting objective; they are not an independent false-positive estimate.",
                "Held-out validation details remain projection-omitted; thresholds and testing decisions are fully recovered independently of that optional table."
            ]}
        output.mkdir(parents=True)
        _write_json(output / "guidance_morph_closure.json", result)
        for name, rows in tables.items():
            _write_csv(output / (name + ".csv"), rows)
        print(result["summary"])
        print(tables["gmbt_guidance_condition_summary"])
        return result
    finally:
        source.close()
        audit.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compact-zip", type=Path, default=COMPACT)
    parser.add_argument("--audit-zip", type=Path, default=AUDIT)
    args = parser.parse_args()
    run(args.output.resolve(), source_zip=args.compact_zip, audit_zip=args.audit_zip)
